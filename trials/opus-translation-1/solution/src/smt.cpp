// Phrase-based translation system: extraction, smoothing, joint n-gram models, cube-pruned beam decoding, line-search tuning.
#include "common.h"
#include <unordered_set>
typedef unsigned char u8;
enum { WP,PP,PEF,PFE,LEF,LFE,CEF,CFE,CT1,CT2,OOV,UNT,UNS,BKO,XS1,XS2,XS3,XS4, NS, LMF=NS,CLM,JTR,JTC,DIS,HPM,HPS,HPD,HNM,HNS,HND,CL2,SWP,SWN,DW2, NF };
const int ND=NF-NS;
static const char*FN[NF]={"WP","PP","PEF","PFE","LEF","LFE","CEF","CFE","CT1","CT2","OOV","UNT","UNS","BKO","XS1","XS2","XS3","XS4","LMF","CLM","JTR","JTC","DIS","HPM","HPS","HPD","HNM","HNS","HND","CL2","SWP","SWN","DW2"};
static map<string,string> A; 
static string arg(const string&k,const string&d){ auto it=A.find(k); return it==A.end()?d:it->second; }
static int argi(const string&k,int d){ return atoi(arg(k,to_string(d)).c_str()); }
static double argf(const string&k,double d){ auto it=A.find(k); return it==A.end()?d:atof(it->second.c_str()); }

struct CCount { // concurrent hash counter
  vector<atomic<u64>> k; vector<atomic<u32>> v; u64 mask;
  CCount(int bits):k(1ull<<bits),v(1ull<<bits),mask((1ull<<bits)-1){ parfor(64,NT,[&](int b,int){ size_t n=k.size(); for(size_t i=n*b/64;i<n*(b+1)/64;i++){ k[i].store(0,memory_order_relaxed); v[i].store(0,memory_order_relaxed);} },1); }
  bool add(u64 h,u32 c=1){ if(!h)h=1; u64 i=h&mask; bool nw=false; for(;;){ u64 x=k[i].load(memory_order_relaxed); if(x==h) break; if(!x){ u64 z=0; if(k[i].compare_exchange_strong(z,h)){ nw=true; break; } if(z==h) break; } i=(i+1)&mask; } v[i].fetch_add(c,memory_order_relaxed); return nw; }
  u32 get(u64 h) const { if(!h)h=1; u64 i=h&mask; for(;;){ u64 x=k[i].load(memory_order_relaxed); if(x==h) return v[i].load(memory_order_relaxed); if(!x) return 0; i=(i+1)&mask; } }
};
typedef vector<int> IV;
struct JT { signed char pos; u32 tok,ct; signed char lp; u8 tj; }; // pos: jump check position, lp/tj: link used by the context model
struct Phrase { u32 w0,j0; u8 len,nj,fl; float s[NS]; float hp[3],hn[3]; };
const u32 JBASE=0xF0000000u; // jump tokens
static inline u32 jumpTok(int d){ int c; if(d<=-7)c=0; else if(d<=-4)c=1; else if(d<=-2)c=2; else if(d==-1)c=3; else if(d==0)c=4; else if(d==2)c=5; else if(d<=4)c=6; else if(d<=7)c=7; else c=8; return JBASE+c; }
static inline u32 pairTok(u32 e,u32 f){ return (u32)(mix64(((u64)e<<32|f)+0x5bd1e995)&0x7FFFFFFF); }
const u32 SIG=0x7FFFFFF1,EPS=0x7FFFFFF2;

struct Data { Vocab sv,tv; vector<IV> S,T; vector<vector<vector<pair<u8,u8>>>> AL; vector<int> sc,tc,tc2; int nsc=0,ntc=0; vector<double> scnt; } D;
struct Model { NGramLM lm,clm,cl2,jt,jc; int LO,CO,C2O,JO,JCO; vector<Phrase> ph; vector<u32> W; vector<JT> J; struct PIx{ u32 first,second,c; }; unordered_map<u64,PIx> idx; vector<int> stem; int SL=5; vector<float> uns; } M;
static float WT[NF];
struct SentLex { vector<int> t2m; vector<float> prior; int V=0; map<string,vector<float>> sc; int V2=0; map<string,vector<float>> sc2; vector<pair<u64,int>> bt; 
  inline int big(u32 a,u32 b) const { u64 k=((u64)a<<32|b)+1; u64 i=mix64(k)&(bt.size()-1); for(;;){ if(bt[i].first==k) return bt[i].second; if(!bt[i].first) return -1; i=(i+1)&(bt.size()-1); } } } SL;
static void loadLex(const string&dir,const vector<string>&sets){ ifstream in(dir+"dwl.vocab"); string l; while(getline(in,l)){ size_t t=l.find('\t'); int id=D.tv.add(l.substr(0,t)); if((int)SL.t2m.size()<=id) SL.t2m.resize(id+1000,-1); SL.t2m[id]=SL.V++; SL.prior.push_back(atof(l.c_str()+t+1)); } { ifstream i2(dir+"dwl2.vocab"); SL.bt.assign(1<<16,{0,0}); while(getline(i2,l)){ size_t a=l.find(' '),t=l.find('\t'); string x=l.substr(0,a),y=l.substr(a+1,t-a-1); u32 p=x=="<s>"?W_BOS:D.tv.add(x),q=y=="</s>"?W_EOS:D.tv.add(y); u64 k=((u64)p<<32|q)+1; u64 i=mix64(k)&(SL.bt.size()-1); while(SL.bt[i].first) i=(i+1)&(SL.bt.size()-1); SL.bt[i]={k,SL.V2++}; } for(auto&n:sets){ FILE*f=fopen((dir+"dwl2."+n+".bin").c_str(),"rb"); if(!f) continue; fseek(f,0,SEEK_END); size_t z=ftell(f)/4; rewind(f); auto&v=SL.sc2[n]; v.resize(z); if(fread(v.data(),4,z,f)!=z) exit(1); fclose(f); } } for(auto&n:sets){ FILE*f=fopen((dir+"dwl."+n+".bin").c_str(),"rb"); if(!f){ fprintf(stderr,"no lexical scores for %s\n",n.c_str()); continue; } fseek(f,0,SEEK_END); size_t z=ftell(f)/4; rewind(f); auto&v=SL.sc[n]; v.resize(z); if(fread(v.data(),4,z,f)!=z) exit(1); fclose(f); } }

static u64 hseq(const int*p,int n){ u64 h=n; for(int i=0;i<n;i++) h=hcomb(h,p[i]); return h; }
template<class G> static u64 hseqm(const int*p,int n,G g){ u64 h=n+1000; for(int i=0;i<n;i++) h=hcomb(h,g(p[i])); return h; }
static u64 hstem(const int*p,int n){ u64 h=n+77777; for(int i=0;i<n;i++) h=hcomb(h,p[i]<(int)M.stem.size()?M.stem[p[i]]:-1-p[i]); return h; }
static int clsOf(const vector<int>&c,int w){ return w<(int)c.size()&&c[w]>0?c[w]:0; }
// joint token sequence for target span [es,ee] of a sentence/phrase; al: per target word sorted source positions
static void jointSeq(const vector<vector<int>>&al,const int*e,const int*f,int off,vector<JT>&out){
  int n=al.size(); for(int j=0;j<n;j++){ int w=e[j]; u32 ec=clsOf(D.tc,w); if(al[j].empty()){ out.push_back({-1,pairTok(w,EPS),pairTok(ec,EPS),-1,(u8)j}); continue; }
    if(j&&al[j]==al[j-1]){ out.push_back({-1,pairTok(w,SIG),pairTok(ec,SIG),(signed char)(al[j][0]+off),(u8)j}); continue; }
    bool first=true; for(int i:al[j]){ int fw=f[i]; u32 fc=clsOf(D.sc,fw); if(first) out.push_back({(signed char)(i+off),pairTok(w,fw),pairTok(ec,fc),(signed char)(i+off),(u8)j}); else out.push_back({(signed char)(i+off),pairTok(SIG,fw),pairTok(SIG,fc),(signed char)(i+off),(u8)j}); first=false; } }
}
struct Rec{ u64 f,e; u32 sent; u8 fs,fe,es,ee,o,al; };
static void loadClasses(const string&p,const Vocab&v,vector<int>&c,int&n){ c.assign(v.size(),0); n=0; ifstream in(p); string l; while(getline(in,l)){ size_t t=l.find('\t'); int id=v.get(l.substr(0,t)); int k=atoi(l.c_str()+t+1); n=max(n,k); if(id>=0) c[id]=k; } }
static vector<vector<pair<u8,u8>>> loadAl(const string&p){ ifstream in(p); if(!in){ fprintf(stderr,"no alignment %s\n",p.c_str()); exit(1);} vector<vector<pair<u8,u8>>> r; string l; while(getline(in,l)){ vector<pair<u8,u8>> v; const char*c=l.c_str(); while(*c){ int a=strtol(c,(char**)&c,10); c++; int b=strtol(c,(char**)&c,10); while(*c==' ')c++; if(a<250&&b<250) v.push_back({(u8)a,(u8)b}); } r.push_back(v); } return r; }

static void buildModel(const vector<vector<IV>*>&inputs){
  double t0=nowsec(); int n=D.S.size(); int ML=argi("maxphr",7); 
  // --- language models in parallel
  M.LO=argi("lmo",5); M.CO=argi("clmo",7); M.JO=argi("jo",5); M.JCO=argi("jco",7); M.C2O=argi("cl2o",7); bool useJ=argi("jtr",1);
  vector<thread> th;
  th.emplace_back([&]{ vector<vector<u32>> s(n); for(int k=0;k<n;k++) s[k].assign(D.T[k].begin(),D.T[k].end()); M.lm.build(s,M.LO); });
  th.emplace_back([&]{ vector<vector<u32>> s(n); for(int k=0;k<n;k++) for(int w:D.T[k]) s[k].push_back(clsOf(D.tc,w)); M.clm.build(s,M.CO); });
  if(D.tc2.size()) th.emplace_back([&]{ vector<vector<u32>> s(n); for(int k=0;k<n;k++) for(int w:D.T[k]) s[k].push_back(clsOf(D.tc2,w)); M.cl2.build(s,M.C2O); });
  auto mkJ=[&](bool cl){ vector<vector<u32>> s; auto&AL=D.AL[0]; for(int k=0;k<n;k++){ int J=D.T[k].size(); vector<vector<int>> al(J); for(auto&p:AL[k]) if(p.first<D.S[k].size()&&p.second<J) al[p.second].push_back(p.first); for(auto&v:al) sort(v.begin(),v.end()); vector<JT> o; jointSeq(al,D.T[k].data(),D.S[k].data(),0,o); vector<u32> t; int jp=-1; for(auto&x:o){ if(x.pos>=0){ int d=x.pos-jp; if(d!=1) t.push_back(jumpTok(d)); jp=x.pos; } t.push_back(cl?x.ct:x.tok); } s.push_back(move(t)); } return s; };
  if(useJ){ th.emplace_back([&]{ auto s=mkJ(false); M.jt.build(s,M.JO); }); th.emplace_back([&]{ auto s=mkJ(true); M.jc.build(s,M.JCO); }); }
  for(auto&x:th) x.join();
  fprintf(stderr,"LMs built: %zu %zu %zu %zu  %.1fs\n",M.lm.n_entries,M.clm.n_entries,M.jt.n_entries,M.jc.n_entries,nowsec()-t0);
  // --- needed source phrases
  unordered_set<u64> need; for(auto*in:inputs) for(auto&s:*in) for(int i=0;i<(int)s.size();i++) for(int l=1;l<=ML&&i+l<=(int)s.size();l++) { need.insert(hseq(&s[i],l)); if(M.stem.size()&&l<=M.SL) need.insert(hstem(&s[i],l)); }
  // bloom-ish fast filter
  vector<u64> bf(1<<20,0); for(u64 h:need){ bf[(h>>20)&0xFFFFF]|=1ull<<(h&63); }
  // --- lexical tables from alignment links
  unordered_map<u64,float> wef; wef.reserve(1<<21); vector<double> cs(D.sv.size()+1,0),ct(D.tv.size()+1,0); int NUS=D.sv.size(),NUT=D.tv.size(); M.uns.assign(D.sv.size()+1,0); vector<double> stot(D.sv.size()+1,0);
  for(auto&AL:D.AL) for(int k=0;k<n;k++){ vector<char> a(D.S[k].size(),0),b(D.T[k].size(),0); for(auto&p:AL[k]){ if(p.first>=a.size()||p.second>=b.size()) continue; a[p.first]=b[p.second]=1; int f=D.S[k][p.first],e=D.T[k][p.second]; wef[(u64)f<<32|e]++; cs[f]++; ct[e]++; } for(size_t i=0;i<a.size();i++){ stot[D.S[k][i]]++; if(!a[i]){ int f=D.S[k][i]; wef[(u64)f<<32|(u32)NUT]++; cs[f]++; ct[NUT]++; M.uns[f]++; } } for(size_t j=0;j<b.size();j++) if(!b[j]){ int e=D.T[k][j]; wef[(u64)NUS<<32|(u32)e]++; cs[NUS]++; ct[e]++; } }
  for(size_t i=0;i<M.uns.size();i++) M.uns[i]/=max(1.0,stot[i]);
  // --- extraction
  CCount cE(25),cP(26),cCF(25),cCE(25),cCP(26); vector<vector<Rec>> recs(NT); atomic<long> nex(0),npair(0); bool wc=argi("wctm",1);
  auto N1E=make_unique<CCount>(25); auto sc=[&](int w){ return (u64)clsOf(D.sc,w); }; auto tc=[&](int w){ return (u64)clsOf(D.tc,w); };
  parfor(n,NT,[&](int k,int t){ unordered_set<u32> done; // union of occurrences over the alignments
   for(size_t ai=0;ai<D.AL.size();ai++){
    const IV&S=D.S[k],&T=D.T[k]; int I=S.size(),J=T.size(); if(I>250||J>250||!I||!J) return; const bool multi=D.AL.size()>1; vector<int> lo(I,1000),hi(I,-1),tlo(J,1000),thi(J,-1); for(auto&p:D.AL[ai][k]){ int i=p.first,j=p.second; if(i>=I||j>=J) continue; lo[i]=min(lo[i],j); hi[i]=max(hi[i],j); tlo[j]=min(tlo[j],i); thi[j]=max(thi[j],i); }
    // corners of blocks of any size
    vector<char> BR((I+2)*(J+2),0),BL(BR),TL(BR),TR(BR); int W=J+2; struct Q{ int i1,i2,j1,j2; }; vector<Q> q; 
    for(int i1=0;i1<I;i1++){ int a=1000,b=-1; for(int i2=i1;i2<I;i2++){ a=min(a,lo[i2]); b=max(b,hi[i2]); if(b<0) continue; bool ok=true; for(int j=a;j<=b;j++) if(thi[j]>=0&&(tlo[j]<i1||thi[j]>i2)){ ok=false; break; } if(!ok) continue; 
        for(int j=b;j<J&&(j==b||thi[j]<0);j++){ BR[(i2+1)*W+j+1]=1; BL[(i1+1)*W+j+1]=1; } for(int j=a;j>=0&&(j==a||thi[j]<0);j--){ TL[(i1+1)*W+j+1]=1; TR[(i2+1)*W+j+1]=1; }
        if(i2-i1<ML&&b-a<ML) q.push_back({i1,i2,a,b}); } }
    for(auto&x:q) for(int j1=x.j1;j1>=0&&(j1==x.j1||thi[j1]<0);j1--) for(int j2=x.j2;j2<J&&(j2==x.j2||thi[j2]<0)&&j2-j1<ML;j2++){ if(multi&&!done.insert((u32)x.i1<<24|(u32)x.i2<<16|(u32)j1<<8|(u32)j2).second) continue;
      u64 fh=hseq(&S[x.i1],x.i2-x.i1+1),eh=hseq(&T[j1],j2-j1+1); nex++; cE.add(eh); if(cP.add(hcomb(fh,eh))){ npair++; N1E->add(eh); }
      if(wc){ u64 cf=hseqm(&S[x.i1],x.i2-x.i1+1,sc),ce=hseqm(&T[j1],j2-j1+1,tc); cCF.add(cf); cCE.add(ce); cCP.add(hcomb(cf,ce)); }
      u64 sh=0; if(M.stem.size()&&x.i2-x.i1<M.SL){ sh=hstem(&S[x.i1],x.i2-x.i1+1); if(!(bf[(sh>>20)&0xFFFFF]>>(sh&63)&1)||!need.count(sh)) sh=0; } bool inn=(bf[(fh>>20)&0xFFFFF]>>(fh&63)&1)&&need.count(fh); if(!inn&&!sh) continue; 
      int op=2,on=2; if((x.i1==0&&j1==0)||(x.i1>0&&j1>0&&BR[x.i1*W+j1])) op=0; else if(x.i2+1<I&&j1>0&&BL[(x.i2+2)*W+j1]) op=1; if((x.i2==I-1&&j2==J-1)||(x.i2+1<I&&j2+1<J&&TL[(x.i2+2)*W+j2+2])) on=0; else if(x.i1>0&&j2+1<J&&TR[x.i1*W+j2+2]) on=1;
      if(inn) recs[t].push_back({fh,eh,(u32)k,(u8)x.i1,(u8)x.i2,(u8)j1,(u8)j2,(u8)(op|on<<2),(u8)ai}); if(sh) recs[t].push_back({sh,eh,(u32)k,(u8)x.i1,(u8)x.i2,(u8)j1,(u8)j2,(u8)(op|on<<2),(u8)ai}); }
  } },64);
  size_t nk=0; for(auto&r:recs) nk+=r.size(); fprintf(stderr,"extracted %ld pairs, distinct %ld, kept %zu  %.1fs\n",(long)nex,(long)npair,nk,nowsec()-t0);
  const int BK=64; vector<vector<Rec>> bk(BK); { vector<vector<vector<Rec>>> tb(NT,vector<vector<Rec>>(BK)); parfor(NT,NT,[&](int t,int){ for(auto&r:recs[t]) tb[t][r.f>>58].push_back(r); vector<Rec>().swap(recs[t]); },1); parfor(BK,NT,[&](int b,int){ size_t z=0; for(int t=0;t<NT;t++) z+=tb[t][b].size(); bk[b].reserve(z); for(int t=0;t<NT;t++){ bk[b].insert(bk[b].end(),tb[t][b].begin(),tb[t][b].end()); vector<Rec>().swap(tb[t][b]); } sort(bk[b].begin(),bk[b].end(),[](const Rec&a,const Rec&c){ return a.f!=c.f?a.f<c.f:a.e!=c.e?a.e<c.e:a.sent!=c.sent?a.sent<c.sent:a.fs!=c.fs?a.fs<c.fs:a.es<c.es; }); },1); }
  // discounts for phrase probabilities
  double nn[5]={0}; for(size_t i=0;i<cP.v.size();i++){ u32 c=cP.v[i]; if(c>=1&&c<=4) nn[c]++; } double Y=nn[1]/(nn[1]+2*nn[2]); double DD[4]={0,1-2*Y*nn[2]/nn[1],2-3*Y*nn[3]/nn[2],3-4*Y*nn[4]/nn[3]}; fprintf(stderr,"phrase discounts %.3f %.3f %.3f\n",DD[1],DD[2],DD[3]);
  double gp[3]={1,1,1},gn[3]={1,1,1}; for(auto&b:bk) for(auto&r:b){ gp[r.o&3]++; gn[r.o>>2]++; } double zp=gp[0]+gp[1]+gp[2],zn=gn[0]+gn[1]+gn[2]; for(int i=0;i<3;i++){ gp[i]/=zp; gn[i]/=zn; } fprintf(stderr,"orientation prev %.3f %.3f %.3f next %.3f %.3f %.3f\n",gp[0],gp[1],gp[2],gn[0],gn[1],gn[2]);
  struct Loc{ vector<Phrase> ph; vector<u32> W; vector<JT> J; vector<tuple<u64,u32,u32,u32>> ix; }; vector<Loc> L(BK); int keepN=argi("ptkeep",60); double hsm=argf("hrmsm",8);
  parfor(BK,NT,[&](int b,int){ auto&R=bk[b]; Loc&o=L[b]; for(size_t i=0;i<R.size();){ size_t j=i; while(j<R.size()&&R[j].f==R[i].f) j++; double cf=j-i; double of[3]={0,0,0},on[3]={0,0,0}; struct G{ size_t a,b; }; vector<G> g; for(size_t a=i;a<j;){ size_t c=a; while(c<j&&R[c].e==R[a].e){ of[R[c].o&3]++; on[R[c].o>>2]++; c++; } g.push_back({a,c}); a=c; } double n1f=g.size();
      stable_sort(g.begin(),g.end(),[](const G&x,const G&y){ return x.b-x.a>y.b-y.a; }); 
      // keep the best by joint count, tie-broken by inverse probability
      if((int)g.size()>keepN){ vector<pair<double,int>> v; for(size_t z=0;z<g.size();z++){ double c=g[z].b-g[z].a; v.push_back({-(log(c)+0.3*log(c/cE.get(R[g[z].a].e))),(int)z}); } sort(v.begin(),v.end()); vector<G> g2; for(int z=0;z<keepN;z++) g2.push_back(g[v[z].second]); g=g2; }
      u32 st=o.ph.size(); for(auto&x:g){ const Rec&r0=R[x.a]; double c=x.b-x.a; size_t rep=x.a; auto relAl=[&](const Rec&r){ vector<pair<u8,u8>> v; for(auto&p:D.AL[r.al][r.sent]) if(p.first>=r.fs&&p.first<=r.fe&&p.second>=r.es&&p.second<=r.ee) v.push_back({(u8)(p.first-r.fs),(u8)(p.second-r.es)}); sort(v.begin(),v.end()); return v; };
        auto bestAl=relAl(R[x.a]); if(c>1){ map<vector<pair<u8,u8>>,int> mm; int cap=0; for(size_t z=x.a;z<x.b&&cap<200;z++,cap++) mm[relAl(R[z])]++; int bc=0; for(auto&kv:mm) if(kv.second>bc){ bc=kv.second; bestAl=kv.first; } }
        const int*f=&D.S[r0.sent][r0.fs],*e=&D.T[r0.sent][r0.es]; int fl=r0.fe-r0.fs+1,el=r0.ee-r0.es+1; Phrase p; memset(&p,0,sizeof p); p.fl=fl; p.len=el; p.w0=o.W.size(); for(int z=0;z<el;z++) o.W.push_back(e[z]); vector<vector<int>> al(el),ar(fl); for(auto&q:bestAl){ al[q.second].push_back(q.first); ar[q.first].push_back(q.second); } vector<JT> js; jointSeq(al,e,f,0,js); p.j0=o.J.size(); p.nj=js.size(); for(auto&q:js) o.J.push_back(q);
        double ce=cE.get(r0.e),n1e=N1E->get(r0.e); int ci=min(3,(int)c); double NP=npair; double pef=(c-DD[ci])/cf+ (DD[1]*n1f/cf)*(n1e/NP); double pfe=(c-DD[ci])/ce+(DD[1]*n1e/ce)*(n1f/NP);
        p.s[WP]=el; p.s[PP]=1; p.s[PEF]=log(max(pef,1e-9)); p.s[PFE]=log(max(pfe,1e-9)); double le=0,lf=0; int ut=0,us=0;
        for(int z=0;z<el;z++){ double s=0; if(al[z].empty()){ auto it=wef.find((u64)NUS<<32|(u32)e[z]); s=it==wef.end()?1e-7:it->second/cs[NUS]; ut++; } else { for(int i2:al[z]){ auto it=wef.find((u64)f[i2]<<32|(u32)e[z]); s+=(it==wef.end()?0:it->second)/max(1.0,cs[f[i2]]); } s/=al[z].size(); } le+=log(max(s,1e-7)); }
        for(int z=0;z<fl;z++){ double s=0; if(ar[z].empty()){ auto it=wef.find((u64)f[z]<<32|(u32)NUT); s=it==wef.end()?1e-7:it->second/ct[NUT]; us++; } else { for(int j2:ar[z]){ auto it=wef.find((u64)f[z]<<32|(u32)e[j2]); s+=(it==wef.end()?0:it->second)/max(1.0,ct[e[j2]]); } s/=ar[z].size(); } lf+=log(max(s,1e-7)); }
        p.s[LEF]=le; p.s[LFE]=lf; if(wc){ u64 cfh=hseqm(f,fl,sc),ceh=hseqm(e,el,tc); double a=cCP.get(hcomb(cfh,ceh)); p.s[CEF]=log(max(1e-9,(a-0.5)/cCF.get(cfh))); p.s[CFE]=log(max(1e-9,(a-0.5)/cCE.get(ceh))); }
        p.s[CT1]=c<=1; p.s[CT2]=c<=3; p.s[UNT]=ut; p.s[UNS]=us; double a1[3]={0,0,0},a2[3]={0,0,0}; for(size_t z=x.a;z<x.b;z++){ a1[R[z].o&3]++; a2[R[z].o>>2]++; }
        for(int z=0;z<3;z++){ double bf1=(of[z]+hsm*gp[z])/(cf+hsm),bf2=(on[z]+hsm*gn[z])/(cf+hsm); p.hp[z]=log((a1[z]+hsm*bf1)/(c+hsm)); p.hn[z]=log((a2[z]+hsm*bf2)/(c+hsm)); }
        o.ph.push_back(p); }
      o.ix.push_back({R[i].f,st,(u32)o.ph.size(),(u32)(j-i)}); i=j; } vector<Rec>().swap(R); },1);
  for(auto&o:L){ u32 a=M.W.size(),b=M.J.size(),c=M.ph.size(); for(auto&p:o.ph){ p.w0+=a; p.j0+=b; M.ph.push_back(p); } M.W.insert(M.W.end(),o.W.begin(),o.W.end()); M.J.insert(M.J.end(),o.J.begin(),o.J.end()); for(auto&x:o.ix) M.idx[get<0>(x)]={get<1>(x)+c,get<2>(x)+c,get<3>(x)}; }
  fprintf(stderr,"phrase table: %zu sources %zu entries  %.1fs\n",M.idx.size(),M.ph.size(),nowsec()-t0);
}

#include "reorder.h"
// ------------------------------------------------------------------ local context lexical choice: one ridge regression (Cholesky) per source word
struct CtxModel { static int FB; struct W { vector<u32> lab; vector<float> prior; unordered_map<u64,int> fi; vector<float> w; int K=0; }; vector<W> m; 
  static void feats(const IV&s,int i,vector<u64>&o){ o.clear(); int n=s.size(); auto g=[&](int p){ return p<0||p>=n?0:s[p]+1; }; auto c=[&](int p){ return p<0?1000:p>=n?1001:clsOf(D.sc,s[p]); };
    for(int d=-2;d<=2;d++) if(d){ o.push_back(((u64)(d+3)<<40)|g(i+d)); o.push_back(((u64)(d+13)<<40)|c(i+d)); } o.push_back(((u64)30<<40)|((u64)c(i-1)<<16)|c(i+1)); for(int p=0;p<n;p++) if(p!=i&&abs(p-i)<=12){ o.push_back(((u64)20<<40)|g(p)); o.push_back(((u64)(p<i?21:22)<<40)|c(p)); } if(FB&1){ o.push_back(((u64)40<<40)|(u32)hcomb(g(i-1),g(i+1))); o.push_back(((u64)41<<40)|(u32)hcomb(g(i+1),g(i+2))); o.push_back(((u64)42<<40)|(u32)hcomb(g(i-2),g(i-1))); } if(FB&2) for(int d:{-3,3}){ o.push_back(((u64)(d+3+50)<<40)|g(i+d)); o.push_back(((u64)(d+13+50)<<40)|c(i+d)); } if(FB&4) for(int p=0;p<n;p++) if(abs(p-i)>12) o.push_back(((u64)20<<40)|g(p)); if(FB&8){ o.push_back(((u64)43<<40)|((u64)c(i+1)<<16)|c(i+2)); o.push_back(((u64)44<<40)|((u64)c(i-2)<<16)|c(i-1)); } if(FB&16) for(int p=max(0,i-4);p<=min(n-1,i+4);p++) if(p!=i) o.push_back(((u64)(p<i?45:46)<<40)|g(p));
    sort(o.begin(),o.end()); o.erase(unique(o.begin(),o.end()),o.end()); }
  void build(const vector<vector<IV>*>&ins,double lam,int KM,int FM){ double t0=nowsec(); int V=D.sv.size(); m.resize(V); vector<char> need(V,0); for(auto*in:ins) for(auto&s:*in) for(int w:s) need[w]=1; vector<vector<pair<int,int>>> occ(V); for(size_t k=0;k<D.S.size();k++) for(size_t i=0;i<D.S[k].size();i++) if(need[D.S[k][i]]) occ[D.S[k][i]].push_back({(int)k,(int)i}); vector<int> todo; for(int f=0;f<V;f++) if(occ[f].size()>=20) todo.push_back(f); sort(todo.begin(),todo.end(),[&](int a,int b){ return occ[a].size()>occ[b].size(); }); atomic<int> nm(0);
    parfor(todo.size(),NT,[&](int q,int){ int f=todo[q]; auto oc=occ[f]; if(oc.size()>15000){ mt19937 g(f); shuffle(oc.begin(),oc.end(),g); oc.resize(15000); } int n=oc.size(); vector<vector<u32>> lab(n); unordered_map<u32,int> lc; for(int a=0;a<n;a++){ int k=oc[a].first,i=oc[a].second; for(auto&p:D.AL[0][k]) if(p.first==i&&p.second<D.T[k].size()) lab[a].push_back(D.T[k][p.second]); if(lab[a].empty()) lab[a].push_back(~0u); sort(lab[a].begin(),lab[a].end()); lab[a].erase(unique(lab[a].begin(),lab[a].end()),lab[a].end()); for(u32 e:lab[a]) lc[e]++; }
      vector<pair<int,u32>> lv; for(auto&x:lc) if(x.second>=max(3.0,0.002*n)) lv.push_back({-x.second,x.first}); sort(lv.begin(),lv.end()); if((int)lv.size()>KM) lv.resize(KM); if(lv.empty()) return; W&w=m[f]; int K=lv.size(); unordered_map<u32,int> li; for(int z=0;z<K;z++){ w.lab.push_back(lv[z].second); w.prior.push_back((float)-lv[z].first/n); li[lv[z].second]=z; }
      unordered_map<u64,int> fc; vector<vector<u64>> X(n); for(int a=0;a<n;a++){ feats(D.S[oc[a].first],oc[a].second,X[a]); for(u64 h:X[a]) fc[h]++; } vector<pair<int,u64>> fv; for(auto&x:fc) if(x.second>=3&&x.second<=n-3) fv.push_back({-x.second,x.first}); sort(fv.begin(),fv.end()); int F=min((int)fv.size(),min(FM,20+n/2)); fv.resize(F); for(int z=0;z<F;z++) w.fi[fv[z].second]=z; int d=F+1; vector<float> G(d*d,0),B(d*K,0); vector<int> ix; 
      for(int a=0;a<n;a++){ ix.clear(); for(u64 h:X[a]){ auto it=w.fi.find(h); if(it!=w.fi.end()) ix.push_back(it->second); } ix.push_back(F); for(int x:ix) for(int y:ix) if(y<=x) G[x*d+y]+=1; float y[64]; for(int z=0;z<K;z++) y[z]=-w.prior[z]; for(u32 e:lab[a]){ auto it=li.find(e); if(it!=li.end()) y[it->second]+=1; } for(int x:ix) for(int z=0;z<K;z++) B[x*K+z]+=y[z]; }
      for(int z=0;z<F;z++) G[z*d+z]+=lam; G[F*d+F]+=1; // Cholesky factorisation and two triangular solves
      for(int j=0;j<d;j++){ float*gj=&G[j*d]; for(int k=0;k<j;k++){ float*gk=&G[k*d]; float s2=gj[k]; for(int z=0;z<k;z++) s2-=gj[z]*gk[z]; gj[k]=s2/gk[k]; } float s2=gj[j]; for(int z=0;z<j;z++) s2-=gj[z]*gj[z]; gj[j]=sqrtf(max(s2,1e-6f)); }
      for(int i=0;i<d;i++){ for(int k=0;k<i;k++){ float l=G[i*d+k]; for(int z=0;z<K;z++) B[i*K+z]-=l*B[k*K+z]; } for(int z=0;z<K;z++) B[i*K+z]/=G[i*d+i]; } for(int i=d-1;i>=0;i--){ for(int z=0;z<K;z++) B[i*K+z]/=G[i*d+i]; for(int k=0;k<i;k++){ float l=G[i*d+k]; for(int z=0;z<K;z++) B[k*K+z]-=l*B[i*K+z]; } }
      w.K=K; w.w=B; nm++; },1); fprintf(stderr,"context models: %d  %.1fs\n",(int)nm,nowsec()-t0); }
  // log-ratio of contextual to prior probability for each candidate label of token i; label ~0 is deletion (plain log probability)
  void apply(const IV&s,int i,vector<pair<u32,float>>&o) const { o.clear(); if(s[i]>=(int)m.size()) return; const W&w=m[s[i]]; if(!w.K) return; vector<u64> x; feats(s,i,x); int K=w.K; vector<float> p(w.prior); int F=w.w.size()/K-1; for(int z=0;z<K;z++) p[z]+=w.w[F*K+z]; for(u64 h:x){ auto it=w.fi.find(h); if(it!=w.fi.end()) for(int z=0;z<K;z++) p[z]+=w.w[it->second*K+z]; } for(int z=0;z<K;z++){ float q=min(0.98f,max(p[z],max(0.05f*w.prior[z],1e-4f))); o.push_back({w.lab[z],w.lab[z]==~0u?logf(q):logf(q/w.prior[z])}); } }
} CX; int CtxModel::FB=0; static bool useCX=false;
// ------------------------------------------------------------------ decoder
struct Opt { short s,e; const u32*w; const JT*j; u8 len,nj; float st,est,isw,ibg; int isn; float f[NS]; float hp[3],hn[3]; u32 hh; };
struct Arc { int prev,opt,next; float sc; float d[ND]; };
struct Hyp { u64 cov[4]; short fg,ls,le,jp; float sc,tot; LMState l,c,c2,j,jc; int arc; int last; };
struct NB { vector<u32> w; float f[NF]; float sc; };
struct Params { int pop=200,stack=100,dl=8,topt=25; float beam=12; } P;
struct Decoder {
  vector<Opt> op; vector<vector<vector<int>>> os; vector<vector<Hyp>> st; vector<Arc> arcs; vector<Hyp> tmp; bool u2,uj;
  vector<vector<float>> fc; 
  static inline bool freeR(const u64*c,int a,int b){ for(int i=a;i<b;i++) if(c[i>>6]>>(i&63)&1) return false; return true; }
  static inline bool full(const u64*c,int a,int b){ for(int i=a;i<b;i++) if(!(c[i>>6]>>(i&63)&1)) return false; return true; }
  float futc(const u64*c,int n){ float s=0; int i=0; while(i<n){ if(c[i>>6]>>(i&63)&1){i++;continue;} int j=i; while(j<n&&!(c[j>>6]>>(j&63)&1))j++; s+=fc[i][j]; i=j; } return s; }
  inline void lmAll(const LMState&l0,const LMState&c0,const LMState&d0,const u32*w,int n,LMState&l,LMState&c,LMState&d2,float&a,float&b,float&cc){ LMState x=l0,y=c0,z=d0,t; a=b=cc=0; for(int i=0;i<n;i++){ a+=M.lm.score(x,w[i],t); x=t; b+=M.clm.score(y,clsOf(D.tc,w[i]),t); y=t; if(u2){ cc+=M.cl2.score(z,clsOf(D.tc2,w[i]),t); z=t; } } l=x; c=y; d2=z; }
  struct Cache { vector<vector<pair<u32,float>>> cx; vector<float> sw; bool ok=false; };
  void decode(const IV&src,const float*xs,const float*x2,int K,vector<NB>&out,Cache&ca){
    int n=src.size(); op.clear(); os.assign(n,vector<vector<int>>(9)); arcs.clear(); out.clear(); u2=M.cl2.N>0; uj=M.jt.N>0; if(!n){ return; } const int ML=argi_ml; LMState E; E.len=0; if(!ca.ok){ ca.cx.resize(n); if(useCX) for(int i=0;i<n;i++) CX.apply(src,i,ca.cx[i]); if(useSW) SW.apply(src,ca.sw); ca.ok=true; } auto&cx=ca.cx; auto&sw=ca.sw; auto swv=[&](int i,int j){ return j-i<=SwapModel::DM?sw[i*SwapModel::DM+j-i-1]:-3.0f; };
    for(int i=0;i<n;i++) for(int l=1;l<=ML&&i+l<=n;l++){ auto it=M.idx.find(hseq(&src[i],l)); vector<Opt> v; if(it!=M.idx.end()) for(u32 z=it->second.first;z<it->second.second;z++){ const Phrase&p=M.ph[z]; Opt o; o.s=i; o.e=i+l; o.w=&M.W[p.w0]; o.len=p.len; o.j=&M.J[p.j0]; o.nj=p.nj; memcpy(o.f,p.s,sizeof o.f); memcpy(o.hp,p.hp,12); memcpy(o.hn,p.hn,12); o.hh=z; v.push_back(o); }
      if(M.stem.size()&&l<=M.SL&&BKC>=0&&(it==M.idx.end()||(int)it->second.c<=BKC)){ auto i2=M.idx.find(hstem(&src[i],l)); size_t n0=v.size(); if(i2!=M.idx.end()&&(it==M.idx.end()||i2->second.c>it->second.c)) for(u32 z=i2->second.first;z<i2->second.second;z++){ const Phrase&p=M.ph[z]; Opt o; o.s=i; o.e=i+l; o.w=&M.W[p.w0]; o.len=p.len; bool dup=false; for(size_t q=0;q<n0&&!dup;q++) dup=v[q].len==o.len&&!memcmp(v[q].w,o.w,4*o.len); if(dup) continue; o.j=&M.J[p.j0]; o.nj=p.nj; memcpy(o.f,p.s,sizeof o.f); o.f[BKO]=1; memcpy(o.hp,p.hp,12); memcpy(o.hn,p.hn,12); o.hh=z; v.push_back(o); } }
      if(l==1&&v.empty()){ Opt o; memset(&o,0,sizeof o); o.s=i; o.e=i+1; o.w=&oovw[src[i]]; o.len=1; o.j=&oovj; o.nj=1; o.f[WP]=1; o.f[PP]=1; o.f[OOV]=1; for(int z=0;z<3;z++) o.hp[z]=o.hn[z]=z==0?-0.4f:-1.8f; o.hh=~0u; v.push_back(o); }
      for(auto&o:v){ if(xs){ float a=0,b=0; for(int z=0;z<o.len;z++){ int t=o.w[z]<SL.t2m.size()?SL.t2m[o.w[z]]:-1; if(t>=0){ a+=xs[t]; b+=SL.prior[t]; } } o.f[XS1]=a; o.f[XS2]=b; } if(useCX){ float a=0,b=0; u32 cov=0; for(int z=0;z<o.nj;z++) if(o.j[z].lp>=0){ cov|=1u<<o.j[z].lp; u32 w=o.w[o.j[z].tj]; for(auto&y:cx[o.s+o.j[z].lp]) if(y.first==w){ a+=y.second; break; } } for(int q=0;q<o.e-o.s;q++) if(!(cov>>q&1)){ float g=0; for(auto&y:cx[o.s+q]) if(y.first==~0u){ g=y.second; break; } b+=g; } o.f[XS3]=a; o.f[XS4]=b; } o.isw=0; o.isn=0; o.ibg=0; if(x2) for(int z=1;z<o.len;z++){ int g=SL.big(o.w[z-1],o.w[z]); if(g>=0) o.ibg+=x2[g]; } if(useSW&&o.e-o.s>1){ int fl=o.e-o.s; float ts[8]={0}; int tc[8]={0}; for(int z=0;z<o.nj;z++) if(o.j[z].lp>=0){ ts[o.j[z].lp]+=o.j[z].tj; tc[o.j[z].lp]++; } for(int a=0;a<fl;a++) if(tc[a]) for(int b=a+1;b<fl;b++) if(tc[b]&&ts[a]*tc[b]>ts[b]*tc[a]) { o.isw+=swv(o.s+a,o.s+b); o.isn++; } } float s=WT[SWP]*o.isw+WT[SWN]*o.isn+WT[DW2]*o.ibg; for(int z=0;z<NS;z++) s+=WT[z]*o.f[z]; o.st=s; LMState a,b,c; float x,y,z2; lmAll(E,E,E,o.w,o.len,a,b,c,x,y,z2); s+=WT[LMF]*x+WT[CLM]*y+(u2?WT[CL2]*z2:0); if(uj){ LMState p=E,q=E,t; float r=0,r2=0; int jp=-100; for(int k=0;k<o.nj;k++){ if(o.j[k].pos>=0){ int d=o.j[k].pos-jp; if(jp>-100&&d!=1){ u32 jt=jumpTok(d); r+=M.jt.score(p,jt,t); p=t; r2+=M.jc.score(q,jt,t); q=t; } jp=o.j[k].pos; } r+=M.jt.score(p,o.j[k].tok,t); p=t; r2+=M.jc.score(q,o.j[k].ct,t); q=t; } s+=WT[JTR]*r+WT[JTC]*r2; } o.est=s; }
      sort(v.begin(),v.end(),[](const Opt&a,const Opt&b){ return a.est>b.est; }); if((int)v.size()>P.topt) v.resize(P.topt); for(auto&o:v){ os[i][l].push_back(op.size()); op.push_back(o); } }
    fc.assign(n+1,vector<float>(n+1,-1e9)); for(int l=1;l<=n;l++) for(int i=0;i+l<=n;i++){ float b=-1e9; if(l<=ML&&!os[i][l].empty()) b=op[os[i][l][0]].est; for(int k=i+1;k<i+l;k++) b=max(b,fc[i][k]+fc[k][i+l]); fc[i][i+l]=b; }
    st.assign(n+2,{}); Hyp h0; memset(&h0,0,sizeof h0); h0.fg=0; h0.ls=-1; h0.le=0; h0.jp=-1; h0.sc=0; h0.arc=-1; h0.last=-1; M.lm.init(h0.l); M.clm.init(h0.c); if(u2) M.cl2.init(h0.c2); if(uj){ M.jt.init(h0.j); M.jc.init(h0.jc); } h0.tot=fc[0][n]; st[0].push_back(h0);
    struct Cube{ int m; int hb,he; int s,l; float fut; }; struct It{ float p; int cb; int i,j; int cand; bool operator<(const It&o) const { return p<o.p; } }; vector<Cube> cb; vector<vector<pair<int,int>>> grp(n+1); vector<It> pq; struct CI{ int a; float d[ND]; }; vector<CI> ci; vector<int> tab;
    for(int t=0;t<=n;t++){
      if(t>0){ cb.clear(); pq.clear(); tmp.clear(); ci.clear();
        for(int m=max(0,t-ML);m<t;m++){ int l=t-m; auto&S=st[m]; for(auto&g:grp[m]){ const Hyp&h=S[g.first]; int fg=h.fg; const float hf=h.tot-h.sc; int gs=fg,ge=fg; const float dcost=WT[DIS]; for(int s=fg;s+l<=n;s++){ if(s-fg>P.dl) break; if(s!=fg&&s+l-fg>P.dl+1) break; if(s<ge&&s+l>ge) continue; if(os[s][l].empty()) continue; if(abs(s-h.le)>P.dl) continue; if(s>=ge){ if(h.cov[s>>6]>>(s&63)&1) continue; gs=s; ge=s; while(ge<n&&!(h.cov[ge>>6]>>(ge&63)&1)) ge++; } if(s+l>ge) continue; Cube c; c.m=m; c.hb=g.first; c.he=g.second; c.s=s; c.l=l; c.fut=hf-fc[gs][ge]+(s>gs?fc[gs][s]:0)+(ge>s+l?fc[s+l][ge]:0); cb.push_back(c); float pr=h.sc+op[os[s][l][0]].est+c.fut+dcost*abs(s-h.le); pq.push_back({pr,(int)cb.size()-1,0,0,-1}); } } }
        make_heap(pq.begin(),pq.end()); int pops=0; float best=-1e30; auto&S=st[t]; size_t ts=64; while(ts<(size_t)P.pop*3) ts<<=1; tab.assign(ts,-1);
        auto push=[&](const It&x){ pq.push_back(x); push_heap(pq.begin(),pq.end()); };
        while(!pq.empty()&&pops<P.pop){ pop_heap(pq.begin(),pq.end()); It x=pq.back(); pq.pop_back(); if(x.p<best-P.beam) break; const Cube&c=cb[x.cb];
          if(x.cand<0){ const Hyp&h=st[c.m][c.hb+x.i]; const auto&ol=os[c.s][c.l]; const Opt&o=op[ol[x.j]]; tmp.emplace_back(); ci.emplace_back(); Hyp&g=tmp.back(); CI&q=ci.back(); float*d=q.d; memset(d,0,sizeof(float)*ND); memcpy(g.cov,h.cov,32);
            int s=c.s,e=c.s+c.l; int dist=abs(s-h.le); d[DIS-NS]=dist; int ori; if(h.last<0) ori=s==0?0:2; else if(s>=h.le&&full(h.cov,h.le,s)) ori=0; else if(e<=h.ls&&full(h.cov,e,h.ls)) ori=1; else ori=2; d[HPM-NS+ori]=o.hp[ori]; if(h.last>=0) d[HNM-NS+ori]=op[h.last].hn[ori];
            float a1,a2,a3; lmAll(h.l,h.c,h.c2,o.w,o.len,g.l,g.c,g.c2,a1,a2,a3); d[LMF-NS]=a1; d[CLM-NS]=a2; d[CL2-NS]=a3; g.jp=h.jp; g.j=h.j; g.jc=h.jc;
            if(uj){ LMState w; float r=0,r2=0; int jp=h.jp; for(int k=0;k<o.nj;k++){ if(o.j[k].pos>=0){ int dd=o.j[k].pos+s-jp; if(dd!=1){ u32 jt=jumpTok(dd); r+=M.jt.score(g.j,jt,w); g.j=w; r2+=M.jc.score(g.jc,jt,w); g.jc=w; } jp=o.j[k].pos+s; } r+=M.jt.score(g.j,o.j[k].tok,w); g.j=w; r2+=M.jc.score(g.jc,o.j[k].ct,w); g.jc=w; } g.jp=jp; d[JTR-NS]=r; d[JTC-NS]=r2; }
            for(int i=s;i<e;i++) g.cov[i>>6]|=1ull<<(i&63); g.fg=h.fg; while(g.fg<n&&(g.cov[g.fg>>6]>>(g.fg&63)&1)) g.fg++; g.ls=s; g.le=e; g.last=ol[x.j]; float sc=h.sc+o.st; for(int z=0;z<ND;z++) sc+=WT[NS+z]*d[z]; g.sc=sc; g.tot=sc+c.fut; q.a=c.hb+x.i; if(x2){ float w=0; if(h.l.len&&o.len){ int bg=SL.big(h.l.w[0],o.w[0]); if(bg>=0) w=x2[bg]; } d[DW2-NS]=w+o.ibg; g.sc+=WT[DW2]*w; g.tot+=WT[DW2]*w; } if(useSW){ float w=0; int c0=0; for(int k=h.fg;k<s;k++) if(!(h.cov[k>>6]>>(k&63)&1)){ c0+=e-s; for(int y=s;y<e;y++) w+=swv(k,y); } d[SWP-NS]=w+o.isw; d[SWN-NS]=c0+o.isn; w=WT[SWP]*w+WT[SWN]*c0; g.sc+=w; g.tot+=w; }
            push({g.tot,x.cb,x.i,x.j,(int)tmp.size()-1});
            if(x.j+1<(int)ol.size()){ push({h.sc+op[ol[x.j+1]].est+c.fut+WT[DIS]*dist,x.cb,x.i,x.j+1,-1}); }
            if(x.j==0&&c.hb+x.i+1<c.he){ const Hyp&h2=st[c.m][c.hb+x.i+1]; push({h2.sc+o.est+c.fut+WT[DIS]*dist,x.cb,x.i+1,0,-1}); }
          } else { pops++; Hyp&g=tmp[x.cand]; best=max(best,g.tot); Arc a; a.prev=ci[x.cand].a|0; a.opt=g.last; a.sc=g.sc; memcpy(a.d,ci[x.cand].d,sizeof a.d); a.next=-1; int m=c.m; a.prev=a.prev*256+m; // stack index packed in the low byte
            u64 hh=hcomb(hcomb(hcomb(g.cov[0],g.cov[1]),hcomb(g.cov[2],g.cov[3])),(u64)(u32)g.le<<32|(u32)(unsigned short)g.jp); hh=hcomb(hh,g.l.hash()); hh=hcomb(hh,g.c.hash()); if(u2) hh=hcomb(hh,g.c2.hash()); if(uj){ hh=hcomb(hh,g.j.hash()); hh=hcomb(hh,g.jc.hash()); } hh=hcomb(hh,op[g.last].hh);
            size_t z=hh&(ts-1); bool done=false; while(tab[z]>=0){ Hyp&q=S[tab[z]]; if(memcmp(q.cov,g.cov,32)==0&&q.le==g.le&&q.jp==g.jp&&op[q.last].hh==op[g.last].hh&&q.l==g.l&&q.c==g.c&&(!u2||q.c2==g.c2)&&(!uj||(q.j==g.j&&q.jc==g.jc))){ // recombine
                if(g.sc>q.sc){ q.sc=g.sc; q.tot=g.tot; q.last=g.last; q.ls=g.ls; a.next=q.arc; arcs.push_back(a); q.arc=arcs.size()-1; } else if(K>1){ a.next=arcs[q.arc].next; arcs.push_back(a); arcs[q.arc].next=arcs.size()-1; } done=true; break; } z=(z+1)&(ts-1); }
            if(!done){ arcs.push_back(a); g.arc=arcs.size()-1; tab[z]=S.size(); S.push_back(g); } }
        }
      }
      auto&S=st[t]; if(t<n){ // order hypotheses, keep the best, build groups sharing coverage and last position. arcs refer to stack positions so sort before children exist
        sort(S.begin(),S.end(),[](const Hyp&a,const Hyp&b){ return a.tot>b.tot; }); if((int)S.size()>P.stack) S.resize(P.stack); 
        stable_sort(S.begin(),S.end(),[](const Hyp&a,const Hyp&b){ int c=memcmp(a.cov,b.cov,32); if(c) return c<0; if(a.le!=b.le) return a.le<b.le; return a.sc>b.sc; }); for(int i=0;i<(int)S.size();){ int j=i; while(j<(int)S.size()&&memcmp(S[j].cov,S[i].cov,32)==0&&S[j].le==S[i].le) j++; grp[t].push_back({i,j}); i=j; } }
    }
    // goal
    vector<Arc> fin; float fb=-1e30; for(int i=0;i<(int)st[n].size();i++){ Hyp&h=st[n][i]; Arc a; memset(&a,0,sizeof a); a.prev=i*256+0; a.opt=-1; LMState w; a.d[LMF-NS]=M.lm.score(h.l,W_EOS,w); a.d[CLM-NS]=M.clm.score(h.c,W_EOS,w); if(u2) a.d[CL2-NS]=M.cl2.score(h.c2,W_EOS,w); if(uj){ a.d[JTR-NS]=M.jt.score(h.j,W_EOS,w); a.d[JTC-NS]=M.jc.score(h.jc,W_EOS,w); } if(x2&&h.l.len){ int bg=SL.big(h.l.w[0],W_EOS); if(bg>=0) a.d[DW2-NS]=x2[bg]; } int ori=h.le==n||full(h.cov,h.le,n)?0:2; if(h.last>=0) a.d[HNM-NS+ori]+=op[h.last].hn[ori]; float s=h.sc; for(int z=0;z<ND;z++) s+=WT[NS+z]*a.d[z]; a.sc=s; fin.push_back(a); fb=max(fb,s); }
    if(fin.empty()) return;
    // best-first k-best over the recombination graph; n can exceed 255 only in theory (inputs are capped)
    struct PI{ float pri,back; int stk,hyp; int arc; int par; }; vector<PI> it; vector<pair<float,int>> h; for(auto&a:fin){ it.push_back({a.sc,0,n,a.prev/256,-1-(int)(&a-&fin[0]),-1}); const Hyp&q=st[n][a.prev/256]; it.back().back=a.sc-q.sc; h.push_back({a.sc,(int)it.size()-1}); } make_heap(h.begin(),h.end()); unordered_set<u64> seen; int maxp=K*30+50;
    while(!h.empty()&&(int)out.size()<K&&maxp-->0){ pop_heap(h.begin(),h.end()); auto top=h.back(); h.pop_back(); 
      int cur=top.second; // follow best arcs downwards, pushing alternatives
      for(;;){ PI x=it[cur]; if(x.stk==0) break; const Hyp&q=st[x.stk][x.hyp]; int nxt=-1; for(int a=q.arc;a>=0;a=arcs[a].next){ const Arc&r=arcs[a]; int ps=r.prev&255,ph=r.prev>>8; const Hyp&pr=st[ps][ph]; float edge=r.sc-pr.sc; PI y; y.back=x.back+edge; y.pri=y.back+pr.sc; y.stk=ps; y.hyp=ph; y.arc=a; y.par=cur; it.push_back(y); if(a==q.arc) nxt=it.size()-1; else if(K>1){ h.push_back({y.pri,(int)it.size()-1}); push_heap(h.begin(),h.end()); } } cur=nxt; }
      NB b; memset(b.f,0,sizeof b.f); b.sc=top.first; for(int c=cur;c>=0;c=it[c].par){ int a=it[c].arc; if(a>=0){ const Opt&o=op[arcs[a].opt]; for(int z=0;z<o.len;z++) b.w.push_back(o.w[z]); for(int z=0;z<NS;z++) b.f[z]+=o.f[z]; for(int z=0;z<ND;z++) b.f[NS+z]+=arcs[a].d[z]; } else { const Arc&r=fin[-1-a]; for(int z=0;z<ND;z++) b.f[NS+z]+=r.d[z]; } }
      u64 hs=7; for(u32 w:b.w) hs=hcomb(hs,w); if(seen.insert(hs).second) out.push_back(move(b)); }
  }
  static int argi_ml,BKC; static vector<u32> oovw; static JT oovj;
};
int Decoder::argi_ml=7,Decoder::BKC=0; vector<u32> Decoder::oovw; JT Decoder::oovj={0,1,1,-1,0};

// ------------------------------------------------------------------ BLEU and tuning
struct Ref { unordered_map<u64,int> ng[4]; int len; };
static void mkRef(const vector<u32>&w,Ref&r){ r.len=w.size(); for(int n=1;n<=4;n++) for(int i=0;i+n<=(int)w.size();i++){ u64 h=n; for(int k=0;k<n;k++) h=hcomb(h,w[i+k]); r.ng[n-1][h]++; } }
static void stats(const vector<u32>&w,const Ref&r,int*m){ for(int n=1;n<=4;n++){ unordered_map<u64,int> c; int g=0; for(int i=0;i+n<=(int)w.size();i++){ u64 h=n; for(int k=0;k<n;k++) h=hcomb(h,w[i+k]); auto it=r.ng[n-1].find(h); if(it!=r.ng[n-1].end()){ int&x=c[h]; if(x<it->second){ x++; g++; } } } m[n-1]=g; } m[4]=w.size(); }
static double bleu(const long*m,long hl_unused,long rl,long nsent){ // m[0..3] matches, m[4] hyp length, m[5..7] higher order totals
  double s=0; long tot[4]={m[4],m[5],m[6],m[7]}; for(int i=0;i<4;i++){ if(m[i]<=0||tot[i]<=0) return 0; s+=log((double)m[i]/tot[i]); } double bp=m[4]<rl?1-(double)rl/m[4]:0; return 100*exp(s/4+bp); }
struct Cand { float f[NF]; short m[8]; };
static void setTot(Cand&c,int len){ c.m[4]=len; c.m[5]=max(0,len-1); c.m[6]=max(0,len-2); c.m[7]=max(0,len-3); }
struct Tuner { vector<vector<Cand>> pool; vector<unordered_set<u64>> seen; vector<int> rl; long RL=0; vector<int> act;
  double eval(const float*w){ long m[8]={0}; for(auto&p:pool){ if(p.empty()) continue; int b=0; float bs=-1e30; for(size_t i=0;i<p.size();i++){ float s=0; for(int z=0;z<NF;z++) s+=w[z]*p[i].f[z]; if(s>bs){ bs=s; b=i; } } for(int z=0;z<8;z++) m[z]+=p[b].m[z]; } return bleu(m,0,RL,0); }
  // presorted candidate orders per coordinate make the envelope sweep linear
  vector<vector<vector<unsigned short>>> ordr; // [feature][sentence]
  void presort(const vector<int>&actv){ ordr.assign(NF,{}); for(int z:actv) ordr[z].resize(pool.size()); parfor(pool.size(),NT,[&](int s,int){ auto&p=pool[s]; vector<pair<float,unsigned short>> v(p.size()); for(int z:actv){ for(size_t i=0;i<p.size();i++) v[i]={p[i].f[z],(unsigned short)i}; sort(v.begin(),v.end()); auto&o=ordr[z][s]; o.resize(p.size()); for(size_t i=0;i<v.size();i++) o[i]=v[i].second; } },8); }
  struct Work { vector<vector<float>> a; };
  void scores(const float*w,Work&W){ W.a.resize(pool.size()); for(size_t s=0;s<pool.size();s++){ auto&p=pool[s]; W.a[s].resize(p.size()); for(size_t i=0;i<p.size();i++){ float x=0; for(int z=0;z<NF;z++) x+=w[z]*p[i].f[z]; W.a[s][i]=x; } } }
  // exact search along a line; returns best step and score. zc>=0: coordinate direction
  pair<double,double> line(const Work&W,const float*d,int zc){ struct Ev{ float x; short dm[8]; }; vector<Ev> ev; long cur[8]={0}; vector<int> hull; vector<float> hx; vector<float> B; vector<pair<float,unsigned short>> srt; vector<unsigned short> tmpo;
    for(size_t si=0;si<pool.size();si++){ auto&p=pool[si]; if(p.empty()) continue; const vector<float>&a=W.a[si]; B.resize(p.size()); const unsigned short*o; if(zc>=0){ for(size_t i=0;i<p.size();i++) B[i]=p[i].f[zc]; o=ordr[zc][si].data(); } else { srt.resize(p.size()); for(size_t i=0;i<p.size();i++){ float b=0; for(int z=0;z<NF;z++) b+=d[z]*p[i].f[z]; B[i]=b; srt[i]={b,(unsigned short)i}; } sort(srt.begin(),srt.end()); tmpo.resize(p.size()); for(size_t i=0;i<p.size();i++) tmpo[i]=srt[i].second; o=tmpo.data(); }
      hull.clear(); hx.clear(); size_t n=p.size(); for(size_t q=0;q<n;){ int bi=o[q]; size_t r=q+1; while(r<n&&B[o[r]]==B[bi]){ if(a[o[r]]>a[bi]) bi=o[r]; r++; } q=r; // best intercept among equal slopes
        while(!hull.empty()){ int t=hull.back(); float x=(a[t]-a[bi])/(B[bi]-B[t]); if(x<=hx.back()){ hull.pop_back(); hx.pop_back(); } else { hull.push_back(bi); hx.push_back(x); break; } } if(hull.empty()){ hull.push_back(bi); hx.push_back(-1e30f); } }
      for(int z=0;z<8;z++) cur[z]+=p[hull[0]].m[z]; for(size_t h=1;h<hull.size();h++){ Ev e; e.x=hx[h]; bool nz=false; for(int z=0;z<8;z++){ e.dm[z]=p[hull[h]].m[z]-p[hull[h-1]].m[z]; nz|=e.dm[z]!=0; } if(!nz) continue; if(e.x<-2){ for(int z=0;z<8;z++) cur[z]+=e.dm[z]; } else if(e.x<2) ev.push_back(e); } }
    sort(ev.begin(),ev.end(),[](const Ev&a,const Ev&b){ return a.x<b.x; }); double bs=-1,bx=0; vector<double> xs,vs; double px=-2; for(size_t i=0;i<=ev.size();i++){ double nx=i<ev.size()?ev[i].x:2; if(nx>px+1e-7){ xs.push_back(px); vs.push_back(bleu(cur,0,RL,0)); } if(i<ev.size()){ for(int z=0;z<8;z++) cur[z]+=ev[i].dm[z]; px=max(px,(double)ev[i].x); } }
    int Q=xs.size(); const int R=2; for(int i=0;i<Q;i++){ double s=0,c=0; for(int k=max(0,i-R);k<=min(Q-1,i+R);k++){ double wgt=k==i?2:1; s+=wgt*vs[k]; c+=wgt; } s/=c; double lo=xs[i],hi=i+1<Q?xs[i+1]:2; if(s>bs){ bs=s; bx=(lo+hi)/2; } }
    return {bx,bs}; }
  double optimise(float*w,const vector<int>&actv,int restarts,int seed){ presort(actv); vector<vector<float>> cand; mt19937 rg(seed); normal_distribution<float> nd; for(int r=0;r<restarts;r++){ vector<float> v(w,w+NF); if(r) for(int z:actv) v[z]+=nd(rg)*(r%3==0?0.4f:0.15f)*max(0.03f,fabsf(v[z])); cand.push_back(v); } vector<double> sc(restarts); vector<unsigned> sd(restarts); for(auto&x:sd) x=rg();
    parfor(restarts,NT,[&](int r,int){ auto&v=cand[r]; mt19937 g(sd[r]); normal_distribution<float> n2; double best=eval(v.data()); Work W; scores(v.data(),W); for(int round=0;round<10;round++){ double b0=best; vector<int> o=actv; shuffle(o.begin(),o.end(),g); for(size_t q=0;q<o.size()+4;q++){ float d[NF]={0}; int zc=-1; if(q<o.size()){ zc=o[q]; d[zc]=1; } else for(int z:actv) d[z]=n2(g)*max(0.02f,fabsf(v[z])); auto ln=line(W,d,zc); if(ln.second<=best-0.05) continue; vector<float> u=v; for(int z=0;z<NF;z++) u[z]+=ln.first*d[z]; double e=eval(u.data()); if(e>best+1e-4){ best=e; v=u; scores(v.data(),W); } } if(best<b0+0.01) break; } sc[r]=best; },1);
    int b=max_element(sc.begin(),sc.end())-sc.begin(); fprintf(stderr,"  tuning restarts: first %.3f best %.3f\n",sc[0],sc[b]); for(int k=0;k<NF;k++) w[k]=cand[b][k]; norm(w); return sc[b]; }
  static void norm(float*w){ float nrm=0; for(int k=0;k<NF;k++) if(k!=OOV) nrm+=fabsf(w[k]); for(int k=0;k<NF;k++) w[k]*=3.0f/nrm; }
};
static void saveW(const string&p){ ofstream o(p); for(int i=0;i<NF;i++) o<<FN[i]<<" "<<WT[i]<<"\n"; }
static void loadW(const string&p){ ifstream in(p); string k; float v; while(in>>k>>v) for(int i=0;i<NF;i++) if(k==FN[i]) WT[i]=v; }

int main(int argc,char**argv){
  for(int i=1;i<argc;i++){ string s=argv[i]; size_t e=s.find('='); if(e!=string::npos) A[s.substr(0,e)]=s.substr(e+1); }
  string dir=arg("dir",".")+"/"; double t0=nowsec();
  { auto s=readCorpus(dir+"tr.de"),t=readCorpus(dir+"tr.en"); D.S.resize(s.size()); D.T.resize(t.size()); for(size_t k=0;k<s.size();k++){ for(auto&w:s[k]) D.S[k].push_back(D.sv.add(w)); for(auto&w:t[k]) D.T[k].push_back(D.tv.add(w)); } }
  { string a=arg("al","al.gdfa"); stringstream ss(a); string x; while(getline(ss,x,',')) D.AL.push_back(loadAl(dir+x)); }
  int nTrainS=D.sv.size(); string tset=arg("tune",""),dset=arg("decode",""); vector<string> dn; { stringstream ss(dset); string x; while(getline(ss,x,',')) dn.push_back(x); }
  auto enc=[&](const string&f){ auto c=readCorpus(f); vector<IV> r(c.size()); for(size_t k=0;k<c.size();k++) for(auto&w:c[k]){ r[k].push_back(D.sv.add(w)); if(r[k].size()>=240) break; } return r; };
  vector<IV> tin; vector<vector<IV>> din; if(tset.size()) tin=enc(dir+tset+".de"); for(auto&x:dn) din.push_back(enc(dir+x+".de"));
  Decoder::oovw.assign(D.sv.size(),0); for(int i=0;i<D.sv.size();i++){ string w=D.sv.w[i]; Decoder::oovw[i]=D.tv.add(w); }
  loadClasses(dir+arg("sc","de.c100"),D.sv,D.sc,D.nsc); loadClasses(dir+arg("tc","en.c100"),D.tv,D.tc,D.ntc); if(arg("tc2","").size()){ int z; loadClasses(dir+arg("tc2",""),D.tv,D.tc2,z); }
  vector<vector<IV>*> ins; if(tset.size()) ins.push_back(&tin); for(auto&d:din) ins.push_back(&d); Decoder::argi_ml=argi("maxphr",7); if(argi("stem",0)){ Vocab st; M.stem.assign(D.sv.size(),0); for(int i=0;i<D.sv.size();i++) M.stem[i]=-1-i; ifstream in(dir+"de.stem"); string l; while(getline(in,l)){ size_t t=l.find('\t'); int id=D.sv.get(l.substr(0,t)); if(id>=0) M.stem[id]=st.add(l.substr(t+1)); } Decoder::BKC=argi("bkc",0); } SwapModel::AI=argi("swal",0); buildModel(ins); if(argi("swap",0)){ SW.build(argi("swtrees",48)); useSW=true; } if(argi("ctxeval",0)){ auto rr=readCorpus(dir+tset+".en"); stringstream cs(arg("ctxcfg","20,25,500,0")); string c; while(getline(cs,c,';')){ double l; int K,F,B; sscanf(c.c_str(),"%lf,%d,%d,%d",&l,&K,&F,&B); CtxModel::FB=B; CX.m.clear(); CX.build(ins,l,K,F); double n1=0,h0=0,h1=0,ep=0,e0=0; for(size_t k=0;k<tin.size();k++){ unordered_set<u32> R; for(auto&w:rr[k]) R.insert(D.tv.get(w)); vector<pair<u32,float>> o; for(size_t i=0;i<tin[k].size();i++){ CX.apply(tin[k],i,o); if(o.size()<2) continue; const auto&w=CX.m[tin[k][i]]; int b0=-1,b1=-1; float v0=-1,v1=-1; double z0=0,z1=0,y0=0,y1=0; for(size_t q=0;q<o.size();q++) if(o[q].first!=~0u){ float p=w.prior[q],r=p*exp(o[q].second); if(p>v0){ v0=p; b0=q; } if(r>v1){ v1=r; b1=q; } z0+=p; z1+=r; if(R.count(o[q].first)){ y0+=p; y1+=r; } } if(b0<0) continue; n1++; h0+=R.count(o[b0].first); h1+=R.count(o[b1].first); e0+=y0/z0; ep+=y1/z1; } } fprintf(stderr,"ctx %s tokens %.0f top1 prior %.4f model %.4f | expected prior %.4f model %.4f\n",c.c_str(),n1,h0/n1,h1/n1,e0/n1,ep/n1); } return 0; } if(argi("ctx",0)){ CX.build(ins,argf("ctxlam",20),argi("ctxk",25),argi("ctxf",500)); useCX=true; }
  // initial weights
  for(int i=0;i<NF;i++) WT[i]=0; WT[WP]=0.5; WT[PP]=0.1; WT[PEF]=0.1; WT[PFE]=0.08; WT[LEF]=0.08; WT[LFE]=0.08; WT[CEF]=0.02; WT[CFE]=0.02; WT[OOV]=1; WT[LMF]=0.3; WT[CLM]=0.15; WT[JTR]=0.1; WT[JTC]=0.1; WT[DIS]=-0.03; for(int k=HPM;k<=HND;k++) WT[k]=0.05; WT[UNT]=-0.05; WT[UNS]=-0.05;  if(arg("tc2","").size()) WT[CL2]=0.05;
  if(arg("w","").size()) loadW(arg("w","")); Tuner::norm(WT); P.pop=argi("pop",200); P.stack=argi("stack",100); P.dl=argi("dl",8); P.topt=argi("topt",25); P.beam=argf("beam",12);
  auto readRef=[&](const string&f){ auto c=readCorpus(f); vector<vector<u32>> r(c.size()); for(size_t k=0;k<c.size();k++) for(auto&w:c[k]) r[k].push_back(D.tv.add(w)); return r; };
  map<string,vector<Decoder::Cache>> caches; auto runSet=[&](const vector<IV>&in,int K,vector<vector<NB>>&nb,const string&name){ const float*xs=SL.sc.count(name)?SL.sc[name].data():nullptr; const float*x2=SL.sc2.count(name)&&SL.V2?SL.sc2[name].data():nullptr; nb.assign(in.size(),{}); vector<Decoder> dec(NT); auto&cc=caches[name]; cc.resize(in.size()); parfor(in.size(),NT,[&](int k,int t){ dec[t].decode(in[k],xs?xs+(size_t)k*SL.V:nullptr,x2?x2+(size_t)k*SL.V2:nullptr,K,nb[k],cc[k]); },2); };
  if(argi("dwl",0)){ vector<string> all=dn; if(tset.size()) all.push_back(tset); loadLex(dir,all); }
  fprintf(stderr,"ready %.1fs\n",nowsec()-t0);
  if(tset.size()){ auto rr=readRef(dir+tset+".en"); int n=min((int)tin.size(),argi("tunen",100000)); tin.resize(n); rr.resize(n); vector<Ref> R(n); Tuner T; T.pool.resize(n); T.seen.resize(n); T.RL=0; for(int k=0;k<n;k++){ mkRef(rr[k],R[k]); T.RL+=R[k].len; }
    vector<int> act; string off=","+arg("off","")+","; for(int i=0;i<NF;i++){ if(off.find(string(",")+FN[i]+",")!=string::npos){ WT[i]=0; continue; } if((i==BKO&&M.stem.empty())||((i==XS3||i==XS4)&&!useCX)||((i==SWP||i==SWN)&&!useSW)||(i==DW2&&!SL.V2)||((i==XS1||i==XS2)&&!SL.V)||(i==CL2&&M.cl2.N==0)||((i==JTR||i==JTC)&&M.jt.N==0)) continue; act.push_back(i); }
    int IT=argi("iters",6),K=argi("k",150); float bestW[NF]; double bestB=-1; string wo=arg("wo",dir+"weights"); 
    for(int it=0;it<IT;it++){ double t1=nowsec(); vector<vector<NB>> nb; runSet(tin,K,nb,tset); double t2=nowsec(); long m[8]={0}; size_t nc=0,added=0; for(int k=0;k<n;k++){ for(size_t q=0;q<nb[k].size();q++){ int s[5]; stats(nb[k][q].w,R[k],s); Cand c; memcpy(c.f,nb[k][q].f,sizeof c.f); for(int z=0;z<4;z++) c.m[z]=s[z]; setTot(c,s[4]); if(q==0) for(int z=0;z<8;z++) m[z]+=c.m[z]; u64 h=1; for(int z=0;z<NF;z++){ int v=(int)roundf(c.f[z]*100); h=hcomb(h,(u64)(u32)v); } if(T.seen[k].insert(h).second){ T.pool[k].push_back(c); added++; } } nc+=T.pool[k].size(); }
      double b=bleu(m,0,T.RL,0); fprintf(stderr,"iter %d BLEU %.3f len %.4f decode %.1fs pool %zu added %zu\n",it,b,(double)m[4]/T.RL,t2-t1,nc,added); if(b>bestB){ bestB=b; memcpy(bestW,WT,sizeof WT); saveW(wo); } if(it==IT-1) break;
      T.optimise(WT,act,argi("restarts",12),1234+it); saveW(wo+".cur"); fprintf(stderr,"  mert %.1fs\n",nowsec()-t2); }
    memcpy(WT,bestW,sizeof WT); saveW(wo); for(int i=0;i<NF;i++) fprintf(stderr,"%s=%.4f ",FN[i],WT[i]); fprintf(stderr,"\n"); }
  P.pop=argi("dpop",argi("pop",200)); P.stack=argi("dstack",argi("stack",100)); 
  vector<string> sw; { stringstream ss(arg("sweep","-")); string x; while(getline(ss,x,';')) sw.push_back(x); }
  for(auto&cfg:sw) for(size_t q=0;q<dn.size();q++){ if(cfg!="-"){ stringstream ss(cfg); string x; while(getline(ss,x,':')){ size_t e=x.find('='); string k=x.substr(0,e); double v=atof(x.c_str()+e+1); if(k=="pop")P.pop=v; if(k=="stack")P.stack=v; if(k=="dl")P.dl=v; if(k=="topt")P.topt=v; if(k=="beam")P.beam=v; if(k=="bkc")Decoder::BKC=v; if(k=="w"){ loadW(x.substr(e+1)); Tuner::norm(WT); } } fprintf(stderr,"[%s] ",cfg.c_str()); }
    double t1=nowsec(); int K=argi("nbest",1); vector<vector<NB>> nb; runSet(din[q],K,nb,dn[q]); ofstream o(arg("out",dir+"out")+"."+dn[q]); for(auto&x:nb){ string s; if(x.size()) for(u32 w:x[0].w){ if(!s.empty()) s+=' '; s+=D.tv.w[w]; } o<<s<<"\n"; } o.close();
    ifstream rf(dir+dn[q]+".en"); if(rf){ auto rr=readRef(dir+dn[q]+".en"); if(rr.size()!=nb.size()) continue; long m[8]={0},RL=0; for(size_t k=0;k<nb.size();k++){ Ref r; mkRef(rr[k],r); RL+=r.len; if(nb[k].empty()) continue; int s[5]; stats(nb[k][0].w,r,s); Cand c; for(int z=0;z<4;z++) c.m[z]=s[z]; setTot(c,s[4]); for(int z=0;z<8;z++) m[z]+=c.m[z]; } fprintf(stderr,"%s BLEU %.3f len %.4f  decode %.1fs\n",dn[q].c_str(),bleu(m,0,RL,0),(double)m[4]/RL,nowsec()-t1); }
    if(K>1&&argi("writenb",0)){ ofstream z(arg("out",dir+"out")+"."+dn[q]+".nb"); z<<setprecision(7); for(size_t k=0;k<nb.size();k++) for(auto&b:nb[k]){ z<<k<<"\t"<<b.sc<<"\t"; for(size_t i=0;i<b.w.size();i++) z<<(i?" ":"")<<D.tv.w[b.w[i]]; z<<"\t"; for(int f=0;f<NF;f++) z<<(f?" ":"")<<b.f[f]; z<<"\n"; } } }
}
