#pragma once
#include "tlm.h"
#include "seq.h"
// Context translation models. kind T: target word given aligned source word(s)+context; kind S: realisation of a source word given context
struct CtxModel{ string name,file; char kind='T'; struct At{char t;int k;}; vector<At> at; bool dyn=false; TLM m; vector<u32> ct,cs; int N=0;
  u32 cT(int w)const{ return (size_t)w<ct.size()?ct[w]:0; } u32 cS(int w)const{ return (size_t)w<cs.size()?cs[w]:0; }
  inline void event(u32 w,u32 ah,const int*f,int J,int b,int e,int p1,u32*o)const{ *o++=w; for(auto&a:at){ u32 v=0; int k; switch(a.t){ case 'A': v=ah; break; case 'r': k=e+a.k; v=k>=J?2:f[k]; break; case 'l': k=b-a.k; v=k<0?1:f[k]; break; case 'R': k=e+a.k; v=k>=J?1:cS(f[k]); break; case 'L': k=b-a.k; v=k<0?1:cS(f[k]); break; case 'p': v=p1; break; case 'P': v=p1<=1?p1:cT(p1); break; } *o++=v; } }
};
static inline u32 hA(const int*f,const vector<int>&A){ u64 h=3; for(int a:A) h=hc(h,f[a]); return (u32)(h>>16); }
static inline u32 hB(const int*e,const vector<int>&B){ if(B.empty()) return 7; u64 g=5; for(int b:B) g=hc(g,e[b]); return (u32)(g>>16)|16; }
// spec: name:kind:file:atoms(comma):clsT:clsS ; ...
static vector<CtxModel*> parseCtx(const string&spec){ vector<CtxModel*> r; for(auto&x:splitby(spec,';')){ if(x.empty()) continue; auto p=splitby(x,':'); p.resize(6); auto*m=new CtxModel; m->name=p[0]; m->kind=p[1][0]; m->file=p[2]; for(auto&a:splitby(p[3],',')){ m->at.push_back({a[0],a.size()>1?a[1]-'0':0}); if(a[0]=='p'||a[0]=='P') m->dyn=true; } m->N=m->at.size()+1; if(p[4].size()) m->ct=readCls(p[4]); if(p[5].size()) m->cs=readCls(p[5]); r.push_back(m);} return r; }
