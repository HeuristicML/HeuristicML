#pragma once
#include "common.h"
#include "lm.h"
// Sequence models over a derivation: 0 target words, 1 target classes, 2 word-level minimal units with jumps, 3 class-level minimal units with jumps
struct SeqModel{ string name,file; int type=0,order=5; vector<u32> ct,cs; LM lm; };
static vector<u32> readCls(const string&p){ ifstream f(p); if(!f){cerr<<"no classes "<<p<<"\n"; exit(1);} vector<u32> r; u32 x; while(f>>x) r.push_back(x); return r; }
static const u32 JB=0xFFFFFF00u;
static inline u32 jumpTok(int d){ int m=d>0?d:-d; int q=m==1?1:m==2?2:m<=4?3:m<=7?4:5; return JB+(d>0?q:8+q); }
static inline u32 fold(u64 h){ u32 x=(u32)(h>>16); if(x>=JB) x-=0x1000; if(x<16) x+=16; return x; }
struct SeqInfo{ int jidx=-1,sb=0,se=0; };
template<class AA> static void genSeq(const SeqModel&m,const int*s,const int*t,int tl,const AA&A,vector<u32>&out,SeqInfo&inf){
  out.clear(); inf=SeqInfo();
  if(m.type==0){ for(int i=0;i<tl;i++) out.push_back(t[i]); return; }
  if(m.type==1){ for(int i=0;i<tl;i++) out.push_back((size_t)t[i]<m.ct.size()?m.ct[t[i]]:0); return; }
  int pe=-1000,pi=-1; for(int i=0;i<tl;i++){ u32 tw=m.type==2?t[i]:((size_t)t[i]<m.ct.size()?m.ct[t[i]]:0); u64 h=hc(m.type,tw); auto&a=A[i]; if(a.empty()){ out.push_back(fold(h)); continue; }
    for(auto x:a) h=hc(h,m.type==2?s[x]:((size_t)s[x]<m.cs.size()?m.cs[s[x]]:0)); int sb=a.front(),se=a.back();
    if(pi<0){ inf.jidx=out.size(); inf.sb=sb; } else if(pi==i-1&&A[i]==A[pi]) h=hc(h,777); else { int d=sb-(pe+1); if(d) out.push_back(jumpTok(d)); }
    out.push_back(fold(h)); pe=se; pi=i; } inf.se=pe;
}
// spec: name:type:order:file:tgtclasses:srcclasses  separated by ';'
static vector<SeqModel*> parseModels(const string&spec){ vector<SeqModel*> r; for(auto&x:splitby(spec,';')){ if(x.empty()) continue; auto p=splitby(x,':'); p.resize(6); auto*m=new SeqModel; m->name=p[0]; m->type=stoi(p[1]); m->order=stoi(p[2]); m->file=p[3]; if(p[4].size()) m->ct=readCls(p[4]); if(p[5].size()) m->cs=readCls(p[5]); r.push_back(m);} return r; }
