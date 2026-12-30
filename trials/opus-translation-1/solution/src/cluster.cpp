// Word clustering by the exchange algorithm maximising class-bigram likelihood (discrete search).
#include "common.h"
int main(int argc,char**argv){
  string fi=argv[1],fo=argv[2]; int K=atoi(argv[3]); int IT=argc>4?atoi(argv[4]):12; double t0=nowsec(); auto C=readCorpus(fi); Vocab v; v.add("<s>"); vector<int> tk; for(auto&s:C){ tk.push_back(0); for(auto&w:s) tk.push_back(v.add(w)); } tk.push_back(0);
  int V=v.size(); vector<int> cnt(V,0); for(size_t i=0;i+1<tk.size();i++) cnt[tk[i]]++;
  // sparse successor / predecessor lists
  vector<vector<pair<int,int>>> su(V),pr(V); { vector<u64> b; b.reserve(tk.size()); for(size_t i=0;i+1<tk.size();i++) b.push_back((u64)tk[i]<<32|(u32)tk[i+1]); sort(b.begin(),b.end()); for(size_t i=0;i<b.size();){ size_t j=i; while(j<b.size()&&b[j]==b[i])j++; int a=b[i]>>32,c=(u32)b[i]; su[a].push_back({c,(int)(j-i)}); pr[c].push_back({a,(int)(j-i)}); i=j; } }
  vector<int> ord(V); iota(ord.begin(),ord.end(),0); stable_sort(ord.begin()+1,ord.end(),[&](int a,int b){return cnt[a]>cnt[b];});
  vector<int> cl(V,0); // class 0 reserved for sentence boundary
  for(int r=1;r<V;r++) cl[ord[r]]=1+(r-1)%K; int M=K+1; vector<int> N(M*M,0); vector<long> R(M,0);
  for(int a=0;a<V;a++){ for(auto&x:su[a]) N[cl[a]*M+cl[x.first]]+=x.second; R[cl[a]]+=cnt[a]; }
  const int TB=1<<21; vector<double> xl(TB); for(int i=1;i<TB;i++) xl[i]=i*log((double)i); auto XL=[&](long x)->double{ return x<TB?xl[x]:x*log((double)x); };
  auto obj=[&]{ double f=0; for(int x:N) f+=x? x*log((double)x):0; for(long x:R) f-=2*(x?x*log((double)x):0); return f; };
  for(int it=0;it<IT;it++){ long moved=0;
    for(int r=1;r<V;r++){ int w=ord[r],A=cl[w]; if(cnt[w]==0) continue; static thread_local vector<int> s,p,sn,pn; s.assign(M,0); p.assign(M,0); int self=0; for(auto&x:su[w]) if(x.first==w) self=x.second; else s[cl[x.first]]+=x.second; for(auto&x:pr[w]) if(x.first!=w) p[cl[x.first]]+=x.second;
      // remove w from A
      auto app=[&](int c,int sg){ for(int d=0;d<M;d++){ if(s[d]) N[c*M+d]+=sg*s[d]; if(p[d]) N[d*M+c]+=sg*p[d]; } N[c*M+c]+=sg*self; R[c]+=sg*cnt[w]; };
      app(A,-1); sn.clear(); pn.clear(); for(int d=0;d<M;d++){ if(s[d]) sn.push_back(d); if(p[d]) pn.push_back(d); }
      vector<double> gain(M,-1e300); 
      auto ev=[&](int c){ double g=0; const int*row=&N[c*M]; for(int d:sn) if(d!=c) g+=XL(row[d]+s[d])-XL(row[d]); for(int d:pn) if(d!=c) g+=XL(N[d*M+c]+p[d])-XL(N[d*M+c]); g+=XL(row[c]+s[c]+p[c]+self)-XL(row[c]); g-=2*(XL(R[c]+cnt[w])-XL(R[c])); gain[c]=g; };
      for(int c=1;c<M;c++) ev(c); int best=A; for(int c=1;c<M;c++) if(gain[c]>gain[best]+1e-6) best=c; app(best,1); if(best!=A){ cl[w]=best; moved++; } }
    fprintf(stderr,"cluster it %d moved %ld obj %.1f %.1fs\n",it,moved,obj(),nowsec()-t0); if(moved<V/500) break; }
  ofstream o(fo); for(int i=1;i<V;i++) o<<v.w[i]<<"\t"<<cl[i]<<"\n";
}
