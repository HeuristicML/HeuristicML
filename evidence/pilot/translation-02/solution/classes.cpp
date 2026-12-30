#include "base.h"
// hard exchange clustering on monolingual bigram likelihood
struct Classes{
 int C;
 VI cl,tot,freq; VV mat;
 vector<float> table;
 double g(int v){return table[v];}
 int go(VV&s,int W,int K,int seed,string file){
  C=K;cl.resize(W);VV left(W),right(W);freq.resize(W);
  for(auto&v:s){int a=1;for(int b:v){right[a].push_back(b);left[b].push_back(a);a=b;freq[b]++;}right[a].push_back(2);left[2].push_back(a);}
  int M=accumulate(freq.begin(),freq.end(),0)+2*s.size()+10;
  table.resize(M+1);for(int i=1;i<=M;i++)table[i]=i*log(i);
  VI ord;for(int i=3;i<W;i++)if(freq[i]>=3)ord.push_back(i);
  sort(ord.begin(),ord.end(),[&](int a,int b){return freq[a]>freq[b];});
  mt19937 gen(seed);int r=0;for(int a:ord)cl[a]=(++r-1)%(K-3)+3;
  cl[1]=1;cl[2]=2;
  tot.resize(K);mat.resize(K,VI(K));
  for(int a=1;a<W;a++)for(int b:right[a])mat[cl[a]][cl[b]]++,tot[cl[a]]++;
  VI l(K),rr(K),il,ir;vector<double> score(K);
  for(int it=0;it<22;it++){
   if(it)shuffle(ord.begin(),ord.end(),gen);
   int changed=0;
   for(int a:ord){
    int from=cl[a],n=freq[a],same=0;
    for(int b:left[a])if(b!=a){if(l[cl[b]]++==0)il.push_back(cl[b]);}else same++;
    for(int b:right[a])if(b!=a){if(rr[cl[b]]++==0)ir.push_back(cl[b]);}
    tot[from]-=n;mat[from][from]-=same;
    for(int q:il)mat[q][from]-=l[q];
    for(int q:ir)mat[from][q]-=rr[q];
    double best=-1e100;int id=from;
    for(int j=3;j<K;j++){
     double val=-2*(g(tot[j]+n)-g(tot[j]));
     for(int q:il)if(q!=j)val+=g(mat[q][j]+l[q])-g(mat[q][j]);
     for(int q:ir)if(q!=j)val+=g(mat[j][q]+rr[q])-g(mat[j][q]);
     val+=g(mat[j][j]+l[j]+rr[j]+same)-g(mat[j][j]);
     if(j==from)val+=.001;
     if(val>best){best=val;id=j;}
    }
    changed+=(id!=from);cl[a]=id;
    for(int q:il)mat[q][id]+=l[q],l[q]=0;
    for(int q:ir)mat[id][q]+=rr[q],rr[q]=0;
    il.clear();ir.clear();tot[id]+=n;mat[id][id]+=same;
   }
   if(changed<10)break;
  }
  ofstream out(file);for(int i:cl)out<<i<<'\n';
  return 0;
 }
};
int main(){
 Vocab d,e;VV x=d.load("train.d"),y=e.load(enfile);
 #pragma omp parallel sections
 {
 #pragma omp section
 Classes().go(x,d.n(),92,251,"de.cls");
 #pragma omp section
 Classes().go(y,e.n(),112,333,"en.cls");
 }
 msg("clustered");
}
