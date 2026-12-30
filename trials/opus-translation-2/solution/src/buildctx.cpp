// usage: buildctx vocab.de vocab.en train.de train.en align spec
#include "ctx.h"
int main(int argc,char**argv){ Vocab vd,ve; vd.load(argv[1]); ve.load(argv[2]); Corpus D=readCorpus(argv[3],vd,false),E=readCorpus(argv[4],ve,false); auto al=readAlign(argv[5]); auto ms=parseCtx(argv[6]);
  parfor(ms.size(),1,[&](long z,int){ auto&m=*ms[z]; vector<u32> ev; u32 o[16]; for(size_t s=0;s<D.size();s++){ auto&f=D[s]; auto&e=E[s]; int J=f.size(),I=e.size(); vector<vector<int>> A(I),B(J); for(auto&p:al[s]){ A[p.second].push_back(p.first); B[p.first].push_back(p.second); } for(auto&x:A) sort(x.begin(),x.end()); for(auto&x:B) sort(x.begin(),x.end());
      if(m.kind=='T'){ for(int i=0;i<I;i++) if(A[i].size()){ m.event(e[i],hA(f.data(),A[i]),f.data(),J,A[i].front(),A[i].back(),i?e[i-1]:1,o); ev.insert(ev.end(),o,o+m.N); } } else for(int j=0;j<J;j++){ vector<int> a={j}; m.event(hB(e.data(),B[j]),hA(f.data(),a),f.data(),J,j,j,0,o); ev.insert(ev.end(),o,o+m.N); } }
    m.m.build(ev,m.N); m.m.save(m.file); fprintf(stderr,"ctx %s cap %zu t=%.1f\n",m.name.c_str(),m.m.cap,nowsec()); free(m.m.T); }); }
