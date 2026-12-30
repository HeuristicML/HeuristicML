// usage: buildlm vocab.de vocab.en train.de train.en align spec
#include "seq.h"
int main(int argc,char**argv){ Vocab vd,ve; vd.load(argv[1]); ve.load(argv[2]); Corpus D=readCorpus(argv[3],vd,false),E=readCorpus(argv[4],ve,false); auto al=readAlign(argv[5]); auto ms=parseModels(argv[6]);
  parfor(ms.size(),1,[&](long k,int){ auto&m=*ms[k]; vector<vector<u32>> data(E.size()); for(size_t s=0;s<E.size();s++){ vector<vector<u16>> A(E[s].size()); if(m.type>=2){ for(auto&p:al[s]) A[p.second].push_back(p.first); for(auto&a:A) sort(a.begin(),a.end()); } SeqInfo inf; genSeq(m,D[s].data(),E[s].data(),E[s].size(),A,data[s],inf); if(m.type>=2&&inf.jidx>=0&&inf.sb!=0) data[s].insert(data[s].begin()+inf.jidx,jumpTok(inf.sb)); }
    m.lm.build(data,m.order); m.lm.save(m.file); fprintf(stderr,"lm %s cap %zu t=%.1f\n",m.name.c_str(),m.lm.cap,nowsec()); free(m.lm.T); });
}
