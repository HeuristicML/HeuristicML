// Bigram exchange clustering (discrete search). usage: cluster corpus vocab out C iters minfreq
#include "common.h"
int main(int argc,char**argv){
  Vocab v; v.load(argv[2]); Corpus c=readCorpus(argv[1],v,false); int C=atoi(argv[4]),IT=atoi(argv[5]),mf=atoi(argv[6]); int V=v.size(); vector<long> fr(V,0); for(auto&s:c) for(int x:s) fr[x]++;
  // class ids: 0 = rare/unknown, 1 = sentence boundary, 2.. = learned
  int K=C+2; vector<int> cl(V,0); vector<int> wd; for(int i=3;i<V;i++) if(fr[i]>=mf) wd.push_back(i); stable_sort(wd.begin(),wd.end(),[&](int a,int b){return fr[a]>fr[b];}); for(size_t i=0;i<wd.size();i++) cl[wd[i]]=2+i%C; cl[1]=cl[2]=1;
  vector<unordered_map<int,int>> L(V),R(V); for(auto&s:c){ int p=1; for(size_t i=0;i<=s.size();i++){ int x=i<s.size()?s[i]:1; if(x!=p||x==1){} R[p][x]++; L[x][p]++; p=x; } }
  vector<vector<pair<int,int>>> l(V),r(V); vector<int> self(V,0); for(int i:wd){ for(auto&x:L[i]) if(x.first==i) self[i]=x.second; else l[i].push_back(x); for(auto&x:R[i]) if(x.first!=i) r[i].push_back(x); }
  vector<long> N((size_t)K*K,0),M(K,0); for(int i=0;i<V;i++) for(auto&x:R[i]) { N[(size_t)cl[i]*K+cl[x.first]]+=x.second; } for(int i=0;i<V;i++) M[cl[i]]+=fr[i];
  const int TB=1<<20; vector<double> ht(TB); for(int i=1;i<TB;i++) ht[i]=i*log((double)i); auto h=[&](long n){ return n<TB?ht[n]:n*log((double)n); };
  vector<int> lc(K,0),rc(K,0); mt19937 rng(7);
  for(int it=0;it<IT;it++){ long mv=0; for(int w:wd){ int g=cl[w]; vector<int> li,ri; for(auto&x:l[w]){ int k=cl[x.first]; if(!lc[k]) li.push_back(k); lc[k]+=x.second; } for(auto&x:r[w]){ int k=cl[x.first]; if(!rc[k]) ri.push_back(k); rc[k]+=x.second; }
      for(int k:li) N[(size_t)k*K+g]-=lc[k]; for(int k:ri) N[(size_t)g*K+k]-=rc[k]; N[(size_t)g*K+g]-=self[w]; M[g]-=fr[w];
      double best=-1e300; int bg=g; for(int q=2;q<K;q++){ double d=-2*(h(M[q]+fr[w])-h(M[q])); for(int k:li) if(k!=q){ long n=N[(size_t)k*K+q]; d+=h(n+lc[k])-h(n);} for(int k:ri) if(k!=q){ long n=N[(size_t)q*K+k]; d+=h(n+rc[k])-h(n);} long n=N[(size_t)q*K+q]; d+=h(n+lc[q]+rc[q]+self[w])-h(n); if(d>best+1e-9||(q==g&&d>=best-1e-9)){ best=d; bg=q; } }
      for(int k:li) N[(size_t)k*K+bg]+=lc[k]; for(int k:ri) N[(size_t)bg*K+k]+=rc[k]; N[(size_t)bg*K+bg]+=self[w]; M[bg]+=fr[w]; if(bg!=g){ mv++; cl[w]=bg; } for(int k:li) lc[k]=0; for(int k:ri) rc[k]=0; }
    if(mv<(long)wd.size()/500) { cerr<<"it "<<it<<" moves "<<mv<<"\n"; break; } if(it%5==4) cerr<<"it "<<it<<" moves "<<mv<<"\n"; }
  ofstream o(argv[3]); for(int i=0;i<V;i++) o<<cl[i]<<"\n"; cerr<<"clustered "<<wd.size()<<" words t="<<nowsec()<<"\n";
}
