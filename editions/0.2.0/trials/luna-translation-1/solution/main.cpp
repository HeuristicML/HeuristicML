#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <queue>
#include <string>
#include <unordered_map>
#include <utility>
#include <climits>
#include <vector>
using namespace std;

static constexpr int MAXPH=7;
static inline uint64_t mix64(uint64_t x){ x^=x>>30; x*=0xbf58476d1ce4e5b9ULL; x^=x>>27; x*=0x94d049bb133111ebULL; x^=x>>31; return x; }
static constexpr uint64_t HB=0x9e3779b185ebca87ULL, HL=0xd6e8feb86659fd93ULL;
static inline uint64_t span_hash(const vector<uint32_t>&v,int st,int len){ uint64_t h=0; for(int i=0;i<len;i++) h=h*HB+(uint64_t)v[st+i]+1; return mix64(h^((uint64_t)len*HL)); }
static inline vector<string> split(const string&s){ vector<string> v; size_t i=0; while(i<s.size()){ while(i<s.size()&&(unsigned char)s[i]<=32)i++; if(i>=s.size())break; size_t j=i;while(j<s.size()&&(unsigned char)s[j]>32)j++;v.emplace_back(s.substr(i,j-i));i=j;}return v; }
static vector<string> read_lines(const string&p){ ifstream f(p); if(!f){cerr<<"Cannot open input file: "<<p<<"\n";exit(2);} vector<string> a;string s;while(getline(f,s)){if(!s.empty()&&s.back()=='\r')s.pop_back();a.push_back(move(s));}return a; }
struct Sent { vector<uint32_t> f,e; vector<uint32_t> pi; };
struct Vocab { unordered_map<string,uint32_t> ids; vector<string> tok; Vocab(){tok.emplace_back();} uint32_t get(const string&s){auto it=ids.find(s);if(it!=ids.end())return it->second;uint32_t n=tok.size();tok.push_back(s);ids.emplace(tok.back(),n);return n;} };

// Small static open-addressed map; all keys stored here are nonzero.
struct UMap {
 vector<uint64_t> k; vector<uint32_t> v; size_t mask=0;
 void init(size_t n){size_t c=8;while(c<n)c<<=1;k.assign(c,0);v.assign(c,0);mask=c-1;}
 void put(uint64_t key,uint32_t val){size_t i=mix64(key)&mask;while(k[i]&&k[i]!=key)i=(i+1)&mask;k[i]=key;v[i]=val;}
 uint32_t get(uint64_t key)const{if(!key||k.empty())return 0;size_t i=mix64(key)&mask;while(k[i]){if(k[i]==key)return v[i];i=(i+1)&mask;}return 0;}
};
struct PairMap {
 vector<uint64_t> k; vector<uint32_t> v; size_t mask=0;
 void init(size_t n){size_t c=8;while(c<n)c<<=1;k.assign(c,0);v.assign(c,0);mask=c-1;}
 void put(uint64_t key,uint32_t val){size_t i=mix64(key)&mask;while(k[i]&&k[i]!=key)i=(i+1)&mask;k[i]=key;v[i]=val+1;}
 uint32_t get(uint64_t key)const{size_t i=mix64(key)&mask;while(k[i]){if(k[i]==key)return v[i]-1;i=(i+1)&mask;}return UINT32_MAX;}
};
static inline uint64_t pairkey(uint32_t f,uint32_t e){return ((uint64_t)f<<32)|e;}
static double alignTau=16.0, nullPrior=.08;
static inline double aprior(int i,int m,int j,int n){if(i==0||j==0)return nullPrior;return exp(-alignTau*fabs(((i-.5)/m)-((j-.5)/n)));}

struct CountMap {
 vector<uint64_t> k; vector<uint32_t> v; size_t mask=0;
 void init(size_t n){size_t c=8;while(c<n)c<<=1;k.assign(c,0);v.assign(c,0);mask=c-1;}
 void insert(uint64_t key,uint32_t val){size_t i=mix64(key)&mask;while(k[i]&&k[i]!=key)i=(i+1)&mask;k[i]=key;v[i]=val;}
 uint32_t get(uint64_t key)const{if(!key||k.empty())return 0;size_t i=mix64(key)&mask;while(k[i]){if(k[i]==key)return v[i];i=(i+1)&mask;}return 0;}
};
static void build_count_map(vector<uint64_t>&keys,uint64_t base,CountMap&counts,CountMap&ctx,CountMap&followers,vector<uint32_t>*continuation=nullptr){
 sort(keys.begin(),keys.end()); size_t unique=0; for(size_t i=0;i<keys.size();){size_t j=i+1;while(j<keys.size()&&keys[j]==keys[i])j++;unique++;i=j;}
 counts.init((size_t)(unique*1.55)+8);
 // Prefix groups: aggregate occurrence count and number of distinct next words.
 ctx.init((size_t)(unique*1.15)+8); followers.init((size_t)(unique*1.15)+8);
 if(continuation)fill(continuation->begin(),continuation->end(),0);
 size_t i=0; while(i<keys.size()){
   size_t j=i+1;while(j<keys.size()&&keys[j]==keys[i])j++;
   uint32_t c=(uint32_t)(j-i); counts.insert(keys[i],c);
   if(continuation){uint64_t w=keys[i]%base;if(w<continuation->size())(*continuation)[w]++;}
   uint64_t pref=keys[i]/base; uint64_t total=c; uint32_t nf=1; i=j;
   while(i<keys.size()&&keys[i]/base==pref){size_t z=i+1;while(z<keys.size()&&keys[z]==keys[i])z++;total+=(z-i);nf++;counts.insert(keys[i],(uint32_t)(z-i));if(continuation){uint64_t w=keys[i]%base;if(w<continuation->size())(*continuation)[w]++;}i=z;}
   ctx.insert(pref,(uint32_t)min<uint64_t>(total,UINT32_MAX)); followers.insert(pref,nf);
 }
}
struct LM {
 uint64_t B=0; uint32_t bos=0,eos=0; double D=.75,totalCont=1; vector<uint32_t> uni,cont; CountMap c2,c3,c4,ctx1,ctx2,ctx3,fol2,fol3,fol4;
 double p1(uint32_t w)const { if(w>=cont.size()||!cont[w])return 1e-10;return (double)cont[w]/totalCont; }
 double p2(uint32_t w,uint32_t a)const {uint64_t key=(uint64_t)a*B+w;double den=ctx1.get(a);if(den<=0)return p1(w);double c=c2.get(key),nf=fol2.get(a);double low=p1(w);double p=max(c-D,0.0)/den+(D*nf/den)*low;return max(p,1e-12);}
 double p3(uint32_t w,uint32_t b,uint32_t a)const {uint64_t ctx=(uint64_t)b*B+a,key=ctx*B+w;double den=ctx2.get(ctx);if(den<=0)return p2(w,a);double c=c3.get(key),nf=fol3.get(ctx);double p=max(c-D,0.0)/den+(D*nf/den)*p2(w,a);return max(p,1e-12);}
 double p4(uint32_t w,uint32_t c,uint32_t b,uint32_t a)const {uint64_t ctx=((uint64_t)c*B+b)*B+a,key=ctx*B+w;double den=ctx3.get(ctx);if(den<=0)return p3(w,b,a);double n=c4.get(key),nf=fol4.get(ctx);double p=max(n-D,0.0)/den+(D*nf/den)*p3(w,b,a);return max(p,1e-12);}
 void train(const vector<Sent>&ss,uint32_t vt){
   B=(uint64_t)vt+3;bos=vt+1;eos=vt+2;uni.assign((size_t)B,0);cont.assign((size_t)B,0);
   vector<uint64_t> a2,a3,a4;size_t nt=0;for(auto&s:ss)nt+=s.e.size()+1;
   a2.reserve(nt);a3.reserve(nt);a4.reserve(nt);
   for(auto&s:ss){uint32_t p3=bos,p2=bos,p1i=bos;auto emit=[&](uint32_t w){if(w<uni.size())uni[w]++;a2.push_back((uint64_t)p1i*B+w);a3.push_back(((uint64_t)p2*B+p1i)*B+w);a4.push_back((((uint64_t)p3*B+p2)*B+p1i)*B+w);p3=p2;p2=p1i;p1i=w;};for(uint32_t w:s.e)emit(w);emit(eos);}
   build_count_map(a2,B,c2,ctx1,fol2,&cont);
   vector<uint64_t>().swap(a2);for(uint32_t x:cont)totalCont+=x;if(totalCont<1)totalCont=1;
   build_count_map(a3,B,c3,ctx2,fol3,nullptr);
   vector<uint64_t>().swap(a3);
   build_count_map(a4,B,c4,ctx3,fol4,nullptr);
   vector<uint64_t>().swap(a4);
   cerr<<"LM ready: vocab="<<vt<<" unique2="<<c2.k.size()<<" unique3="<<c3.k.size()<<" unique4="<<c4.k.size()<<"\n";
 }
};
struct Rec {uint64_t s,t;float lex;};
struct Stat {uint64_t s,t;uint32_t cnt;float lex,lf,lr;};
struct Cand {uint32_t off;uint8_t len;float lf,lr,lex;};
struct CandRef {uint32_t begin=0;uint16_t n=0;};
struct TargetRep {uint32_t sent;uint16_t st;uint8_t len;};

struct PhraseIndex {
 vector<uint64_t> key; vector<uint32_t> begin; vector<uint16_t> n; size_t mask=0;
 void build(const vector<pair<uint64_t,CandRef>>&a){size_t c=8;while(c<(size_t)(a.size()*1.5+1))c<<=1;key.assign(c,0);begin.assign(c,0);n.assign(c,0);mask=c-1;for(auto&z:a){size_t i=mix64(z.first)&mask;while(key[i])i=(i+1)&mask;key[i]=z.first;begin[i]=z.second.begin;n[i]=z.second.n;}}
 CandRef find(uint64_t x)const{size_t i=mix64(x)&mask;while(key[i]){if(key[i]==x)return {begin[i],n[i]};i=(i+1)&mask;}return {};}
};
struct LexCand {uint32_t e;float p,pr;};
struct LexRow {vector<LexCand> a;};

static void train_lexical(vector<Sent>&ss,uint32_t fs,uint32_t et,PairMap&pm,vector<float>&pf,vector<float>&pr){
 vector<uint64_t> keys;size_t approx=0;for(auto&s:ss)approx+=(s.f.size()+1)*(s.e.size()+1)-1;keys.reserve(approx);
 for(auto&s:ss){vector<uint32_t> uf=s.f,ue=s.e;sort(uf.begin(),uf.end());uf.erase(unique(uf.begin(),uf.end()),uf.end());sort(ue.begin(),ue.end());ue.erase(unique(ue.begin(),ue.end()),ue.end());for(uint32_t f:uf)keys.push_back(pairkey(f,0));for(uint32_t e:ue)keys.push_back(pairkey(0,e));for(uint32_t f:uf)for(uint32_t e:ue)keys.push_back(pairkey(f,e));}
 sort(keys.begin(),keys.end());keys.erase(unique(keys.begin(),keys.end()),keys.end());
 pm.init((size_t)(keys.size()*1.6+8));for(uint32_t i=0;i<keys.size();i++)pm.put(keys[i],i);
 pf.assign(keys.size(),0);pr.assign(keys.size(),0);vector<uint32_t> dF((size_t)fs+1,0),dE((size_t)et+1,0);
 for(uint32_t i=0;i<keys.size();i++){uint32_t f=keys[i]>>32,e=(uint32_t)keys[i];if(e){pf[i]=1;dF[f]++;}if(f){pr[i]=1;dE[e]++;}}
 for(uint32_t i=0;i<keys.size();i++){uint32_t f=keys[i]>>32,e=(uint32_t)keys[i];if(e&&dF[f])pf[i]=1.0f/dF[f];if(f&&dE[e])pr[i]=1.0f/dE[e];}
 cerr<<"IBM1 cooccurrence pairs="<<keys.size()<<"\n";
 // Pre-index all sentence-level word pairs including directional NULLs.
 for(auto&s:ss){size_t m=s.f.size(),n=s.e.size();s.pi.resize((m+1)*(n+1));for(size_t i=0;i<=m;i++)for(size_t j=0;j<=n;j++){uint32_t f=i? s.f[i-1]:0,e=j?s.e[j-1]:0;if(!f&&!e){s.pi[i*(n+1)+j]=UINT32_MAX;continue;}s.pi[i*(n+1)+j]=pm.get(pairkey(f,e));}}
 for(int it=0;it<6;it++){
   vector<double> cf(keys.size(),0),cr(keys.size(),0);
   for(auto&s:ss){int m=s.f.size(),n=s.e.size(),w=n+1;
     for(int j=1;j<=n;j++){double den=0;for(int i=0;i<=m;i++)den+=pf[s.pi[i*w+j]]*aprior(i,m,j,n);if(den<=1e-300)continue;for(int i=0;i<=m;i++){uint32_t q=s.pi[i*w+j];cf[q]+=(double)pf[q]*aprior(i,m,j,n)/den;}}
     for(int i=1;i<=m;i++){double den=0;for(int j=0;j<=n;j++)den+=pr[s.pi[i*w+j]]*aprior(j,n,i,m);if(den<=1e-300)continue;for(int j=0;j<=n;j++){uint32_t q=s.pi[i*w+j];cr[q]+=(double)pr[q]*aprior(j,n,i,m)/den;}}
   }
   vector<double> sf((size_t)fs+1,0),se((size_t)et+1,0);
   for(uint32_t q=0;q<keys.size();q++){uint32_t f=keys[q]>>32,e=(uint32_t)keys[q];if(e)sf[f]+=cf[q];if(f)se[e]+=cr[q];}
   for(uint32_t q=0;q<keys.size();q++){uint32_t f=keys[q]>>32,e=(uint32_t)keys[q];pf[q]=(e&&sf[f]>0)?(float)(cf[q]/sf[f]):0;pr[q]=(f&&se[e]>0)?(float)(cr[q]/se[e]):0;}
   cerr<<"IBM1 iteration "<<it+1<<" complete\n";
 }
}

static vector<char> align_sentence(const Sent&s,const vector<float>&pf,const vector<float>&pr){
 int m=s.f.size(),n=s.e.size();vector<char> F((size_t)m*n,0),R((size_t)m*n,0);if(!m||!n)return vector<char>((size_t)m*n,0);
 int w=n+1;
 for(int j=0;j<n;j++){double best=-1e300;int bi=-1;for(int i=0;i<=m;i++){uint32_t q=s.pi[i*w+j+1];double p=pf[q];double z=log(max(p,1e-30))+log(aprior(i,m,j+1,n));if(z>best){best=z;bi=i-1;}}if(bi>=0)F[(size_t)bi*n+j]=1;}
 for(int i=0;i<m;i++){double best=-1e300;int bj=-1;for(int j=0;j<=n;j++){uint32_t q=s.pi[(i+1)*w+j];double p=pr[q];double z=log(max(p,1e-30))+log(aprior(j,n,i+1,m));if(z>best){best=z;bj=j-1;}}if(bj>=0)R[(size_t)i*n+bj]=1;}
 vector<char>A((size_t)m*n,0);vector<char>sa(m,0),ta(n,0),un((size_t)m*n,0);for(int i=0;i<m;i++)for(int j=0;j<n;j++){int q=i*n+j;if(F[q]||R[q])un[q]=1;if(F[q]&&R[q]){A[q]=1;sa[i]=1;ta[j]=1;}}
 bool change=true;while(change){change=false;for(int i=0;i<m;i++)for(int j=0;j<n;j++)if(A[(size_t)i*n+j]){for(int di=-1;di<=1;di++)for(int dj=-1;dj<=1;dj++){if(!di&&!dj)continue;int x=i+di,y=j+dj;if(x<0||x>=m||y<0||y>=n)continue;int q=x*n+y;if(un[q]&&!A[q]&&(!sa[x]||!ta[y])){A[q]=1;sa[x]=1;ta[y]=1;change=true;}}}}
 for(int i=0;i<m;i++)for(int j=0;j<n;j++){int q=i*n+j;if(un[q]&&!A[q]&&(!sa[i]||!ta[j])){A[q]=1;sa[i]=1;ta[j]=1;}}
 for(int i=0;i<m;i++)for(int j=0;j<n;j++){int q=i*n+j;if(un[q]&&!A[q]&&!sa[i]&&!ta[j]){A[q]=1;sa[i]=1;ta[j]=1;}}
 return A;
}

struct Model {
 Vocab sv,tv;vector<Sent> train;vector<uint32_t> targetPool;vector<Cand> cand;PhraseIndex pindex;LM lm;vector<LexRow> lexRows;
 void load(const string&sp,const string&tp){auto S=read_lines(sp),T=read_lines(tp);if(S.size()!=T.size()){cerr<<"Unaligned parallel files\n";exit(2);}for(size_t z=0;z<S.size();z++){auto a=split(S[z]),b=split(T[z]);Sent s;s.f.reserve(a.size());s.e.reserve(b.size());for(auto&w:a)s.f.push_back(sv.get(w));for(auto&w:b)s.e.push_back(tv.get(w));train.push_back(move(s));}cerr<<"Loaded bitext sentences="<<S.size()<<" source_types="<<sv.tok.size()-1<<" target_types="<<tv.tok.size()-1<<"\n";}
 void fit(){
   uint32_t fs=sv.tok.size()-1,et=tv.tok.size()-1;PairMap pm;vector<float>pf,pr;train_lexical(train,fs,et,pm,pf,pr);
   // Train an aligned phrase inventory, with symmetric IBM1 links and lexical feature averages.
   vector<Rec> rec;rec.reserve(train.size()*170);unordered_map<uint64_t,uint64_t> reps;reps.reserve(train.size()*35);
   size_t totalLinks=0;
   for(uint32_t si=0;si<train.size();si++){
     Sent&s=train[si];int m=s.f.size(),n=s.e.size();if(!m||!n)continue;vector<char>A=align_sentence(s,pf,pr);for(char x:A)totalLinks+=x;
     vector<vector<uint64_t>> sh(m,vector<uint64_t>(min(MAXPH,m)+1));vector<vector<uint64_t>> th(n,vector<uint64_t>(min(MAXPH,n)+1));
     for(int i=0;i<m;i++){uint64_t h=0;for(int l=1;l<=MAXPH&&i+l<=m;l++){h=h*HB+(uint64_t)s.f[i+l-1]+1;sh[i][l]=mix64(h^((uint64_t)l*HL));}}
     for(int i=0;i<n;i++){uint64_t h=0;for(int l=1;l<=MAXPH&&i+l<=n;l++){h=h*HB+(uint64_t)s.e[i+l-1]+1;th[i][l]=mix64(h^((uint64_t)l*HL));}}
     for(int a=0;a<m;a++){
       int mn=INT_MAX,mx=-1;
       for(int b=a;b<m&&b<a+MAXPH;b++){
         for(int j=0;j<n;j++)if(A[(size_t)b*n+j]){mn=min(mn,j);mx=max(mx,j);}
         if(mx<0||mx-mn+1>MAXPH)continue;
         bool consistent=true;for(int j=mn;j<=mx&&consistent;j++)for(int i=0;i<m;i++)if(A[(size_t)i*n+j]&&(i<a||i>b)){consistent=false;break;}if(!consistent)continue;
         int L=mn,R=mx;
         while(L>0&&R-L+1<MAXPH){bool ok=true;int j=L-1;for(int i=0;i<m;i++)if(A[(size_t)i*n+j]&&(i<a||i>b)){ok=false;break;}if(!ok)break;L--;}
         int H=mx;
         while(H+1<n&&H-L+1<MAXPH){bool ok=true;int j=H+1;for(int i=0;i<m;i++)if(A[(size_t)i*n+j]&&(i<a||i>b)){ok=false;break;}if(!ok)break;H++;}
         for(int l=L;l<=mn;l++)for(int r=mx;r<=H;r++){
           int tl=r-l+1;if(tl>MAXPH)continue;double lx=0;
           for(int j=l;j<=r;j++){double ps=0;int na=0;for(int i=a;i<=b;i++)if(A[(size_t)i*n+j]){ps+=pf[s.pi[(size_t)(i+1)*(n+1)+(j+1)]];na++;}if(!na)ps=pf[s.pi[j+1]];else ps/=na;lx+=log(max(ps,1e-10));}
           uint64_t hs=sh[a][b-a+1],ht=th[l][r-l+1];rec.push_back({hs,ht,(float)lx});
           uint64_t loc=((uint64_t)si<<32)|((uint64_t)l<<16)|(uint64_t)(r-l+1);reps.emplace(ht,loc);
         }
       }
     }
   }
   cerr<<"Aligned links="<<totalLinks<<" phrase occurrences="<<rec.size()<<"\n";
   // Lexical fallbacks for source words that had no extracted one-word phrase.
   lexRows.assign((size_t)fs+1,{});vector<vector<LexCand>> tmp((size_t)fs+1);
   for(uint32_t q=0;q<pm.k.size();q++)if(pm.k[q]){uint64_t key=pm.k[q];uint32_t f=key>>32,e=(uint32_t)key;if(!f||!e)continue;uint32_t ix=pm.v[q]-1;float p=pf[ix],r=pr[ix];if(p>1e-7)tmp[f].push_back({e,p,r});}
   for(uint32_t f=1;f<=fs;f++){auto&v=tmp[f];sort(v.begin(),v.end(),[](auto&a,auto&b){return a.p>b.p;});if(v.size()>12)v.resize(12);lexRows[f].a=move(v);}
   vector<float>().swap(pf);vector<float>().swap(pr);
   // Aggregate phrase counts and lexical-weight means.
   sort(rec.begin(),rec.end(),[](const Rec&a,const Rec&b){return a.s<b.s||(a.s==b.s&&a.t<b.t);});vector<Stat> stats;stats.reserve(rec.size()/2);
   for(size_t i=0;i<rec.size();){size_t j=i+1;double lx=rec[i].lex;while(j<rec.size()&&rec[j].s==rec[i].s&&rec[j].t==rec[i].t){lx+=rec[j].lex;j++;}uint32_t c=(uint32_t)min<size_t>(j-i,UINT32_MAX);stats.push_back({rec[i].s,rec[i].t,c,(float)(lx/(j-i)),0,0});i=j;}
   vector<Rec>().swap(rec);
   // Forward phrase probabilities, using occurrence counts for each source phrase.
   for(size_t i=0;i<stats.size();){size_t j=i;uint64_t sum=0;while(j<stats.size()&&stats[j].s==stats[i].s){sum+=stats[j].cnt;j++;}for(size_t k=i;k<j;k++)stats[k].lf=log((double)stats[k].cnt/max<uint64_t>(1,sum));i=j;}
   vector<uint32_t> ix(stats.size());for(uint32_t i=0;i<ix.size();i++)ix[i]=i;sort(ix.begin(),ix.end(),[&](uint32_t a,uint32_t b){if(stats[a].t!=stats[b].t)return stats[a].t<stats[b].t;return stats[a].s<stats[b].s;});
   for(size_t i=0;i<ix.size();){size_t j=i;uint64_t sum=0;while(j<ix.size()&&stats[ix[j]].t==stats[ix[i]].t){sum+=stats[ix[j]].cnt;j++;}for(size_t k=i;k<j;k++)stats[ix[k]].lr=log((double)stats[ix[k]].cnt/max<uint64_t>(1,sum));i=j;}
   vector<uint32_t>().swap(ix);
   vector<Cand> kept;vector<pair<uint64_t,CandRef>> refs;refs.reserve(stats.size()/2);
   const int TOP=24;
   for(size_t i=0;i<stats.size();){size_t j=i+1;while(j<stats.size()&&stats[j].s==stats[i].s)j++;vector<size_t> order(j-i);for(size_t k=0;k<order.size();k++)order[k]=i+k;
     sort(order.begin(),order.end(),[&](size_t a,size_t b){double xa=stats[a].lf+.22*stats[a].lr+.18*stats[a].lex,xb=stats[b].lf+.22*stats[b].lr+.18*stats[b].lex;if(xa!=xb)return xa>xb;return stats[a].cnt>stats[b].cnt;});
     size_t take=min<size_t>(TOP,order.size());CandRef r{(uint32_t)kept.size(),(uint16_t)take};for(size_t u=0;u<take;u++){auto&x=stats[order[u]];auto it=reps.find(x.t);if(it==reps.end())continue;uint64_t loc=it->second;uint32_t si=loc>>32;uint16_t st=(loc>>16)&0xffff;uint8_t len=loc&0xff;uint32_t off=targetPool.size();for(int z=0;z<len;z++)targetPool.push_back(train[si].e[st+z]);kept.push_back({off,len,x.lf,x.lr,x.lex});}
     r.n=(uint16_t)(kept.size()-r.begin);if(r.n)refs.push_back({stats[i].s,r});i=j;
   }
   cand=move(kept);pindex.build(refs);cerr<<"Phrase pairs="<<stats.size()<<" kept="<<cand.size()<<" target_pool_tokens="<<targetPool.size()<<"\n";
   vector<Stat>().swap(stats);vector<pair<uint64_t,CandRef>>().swap(refs);unordered_map<uint64_t,uint64_t>().swap(reps);pm=PairMap{};
   // Phrase extraction no longer needs source/target training sentences; LM is built first.
   lm.train(train,et);
   vector<Sent>().swap(train);
 }
};
struct Trace {int parent;uint32_t ci;uint16_t st;uint8_t slen;};
struct Hyp {array<uint64_t,4> mask{};uint16_t covered=0,lastEnd=0;uint32_t h1=0,h2=0,h3=0;double score=0;int trace=-1;};
struct Beam {
 vector<Hyp> a;int cap=40;static bool cmp(const Hyp&x,const Hyp&y){return x.score>y.score;} // min heap
 void add(Hyp h,Trace tr,vector<Trace>&traces){
   if((int)a.size()>=cap){if(h.score<=a.front().score)return;pop_heap(a.begin(),a.end(),cmp);a.pop_back();}
   h.trace=(int)traces.size();traces.push_back(tr);a.push_back(h);push_heap(a.begin(),a.end(),cmp);
 }
};
struct Decoder {
 Model&m;double lmW=.15,revW=.22,lexW=.18,wordW=.70,distW=.13;int beamW=80,maxDist=9;
 Decoder(Model&mm):m(mm){auto get=[&](const char*k,double d){const char*x=getenv(k);return x?atof(x):d;};lmW=get("LM_W",lmW);revW=get("REV_W",revW);lexW=get("LEX_W",lexW);wordW=get("WORD_W",wordW);distW=get("DIST_W",distW);const char*b=getenv("BEAM");if(b)beamW=max(4,atoi(b));}
 static inline bool hit(const Hyp&h,const array<uint64_t,4>&x){for(int q=0;q<4;q++)if(h.mask[q]&x[q])return true;return false;}
 static inline void addmask(Hyp&h,const array<uint64_t,4>&x){for(int q=0;q<4;q++)h.mask[q]|=x[q];}
 string decode(const string&line){vector<string> raw=split(line);int n=raw.size();if(!n)return string(".");if(n>256){ // This domain's sentence lengths are far below the fixed bitset capacity; preserve excess as copied tokens.
   string out;for(int i=0;i<n;i++){if(i)out+=' ';out+=raw[i];}return out;
 }
 vector<uint32_t> f(n);for(int i=0;i<n;i++){auto it=m.sv.ids.find(raw[i]);f[i]=(it==m.sv.ids.end()?0:it->second);}
 vector<CandRef> refs((size_t)n*(MAXPH+1));vector<array<uint64_t,4>> masks((size_t)n*(MAXPH+1));
 for(int i=0;i<n;i++){
   uint64_t h=0;for(int l=1;l<=MAXPH&&i+l<=n;l++){h=h*HB+(uint64_t)f[i+l-1]+1;uint64_t hh=mix64(h^((uint64_t)l*HL));size_t z=(size_t)i*(MAXPH+1)+l;refs[z]=m.pindex.find(hh);array<uint64_t,4> ms{};for(int k=i;k<i+l;k++)ms[k>>6]|=1ULL<<(k&63);masks[z]=ms;
     if(!refs[z].n&&l==1){uint32_t off=(uint32_t)m.targetPool.size();uint16_t cc=0;uint32_t wid=f[i];if(wid&&wid<m.lexRows.size()){
        for(auto&lc:m.lexRows[wid].a){m.targetPool.push_back(lc.e);float pp=max(lc.p,1e-10f),rr=max(lc.pr,1e-10f);m.cand.push_back({off+cc,1,(float)log(pp),(float)log(rr),(float)log(pp)});cc++;}
      }
      if(!cc){m.targetPool.push_back(0);m.cand.push_back({off,1,-2.5f,-2.5f,-2.5f});cc=1;}
      refs[z]={ (uint32_t)m.cand.size()-cc,cc };
   }
   }
 }
 vector<Beam> stacks(n+1);for(auto&b:stacks)b.cap=beamW;Hyp root;root.h1=root.h2=root.h3=m.lm.bos;stacks[0].a.push_back(root);vector<Trace> traces;traces.reserve((size_t)n*beamW*8);
 for(int cov=0;cov<n;cov++){
   auto &here=stacks[cov];if(here.a.empty())continue;
   for(const Hyp&base:here.a){
     bool foundNear=false;
     for(int pass=0;pass<2&&!foundNear;pass++){
       bool any=false;
       for(int i=0;i<n;i++){
         int dd=abs(i-(int)base.lastEnd);if(pass==0&&dd>maxDist)continue;if(pass==1&&dd<=maxDist)continue;
         for(int l=1;l<=MAXPH&&i+l<=n;l++){
           size_t z=(size_t)i*(MAXPH+1)+l;const CandRef rr=refs[z];if(!rr.n||hit(base,masks[z]))continue;any=true;int nc=cov+l;
           for(uint32_t ci=rr.begin;ci<(uint32_t)rr.begin+rr.n;ci++){
             const Cand&c=m.cand[ci];double sc=base.score+c.lf+revW*c.lr+lexW*c.lex+wordW*c.len-distW*dd;uint32_t a=base.h1,b=base.h2,d=base.h3;
             for(int t=0;t<c.len;t++){uint32_t w=m.targetPool[c.off+t];sc+=lmW*log(m.lm.p4(w,d,b,a));d=b;b=a;a=w;}
             Hyp h=base;addmask(h,masks[z]);h.covered=nc;h.lastEnd=i+l;h.h1=a;h.h2=b;h.h3=d;h.score=sc;
             stacks[nc].add(h,{base.trace,ci,(uint16_t)i,(uint8_t)l},traces);
           }
         }
       }
       if(pass==0&&any)foundNear=true;
       if(pass==1)foundNear=true;
     }
   }
 }
 if(stacks[n].a.empty()){string out;for(int i=0;i<n;i++){if(i)out+=' ';out+=raw[i];}return out;}
 Hyp best=stacks[n].a[0];double bestFinal=best.score+lmW*log(m.lm.p4(m.lm.eos,best.h3,best.h2,best.h1));for(auto&h:stacks[n].a){double fs=h.score+lmW*log(m.lm.p4(m.lm.eos,h.h3,h.h2,h.h1));if(fs>bestFinal){best=h;bestFinal=fs;}}
 int tr=best.trace;vector<int> path;while(tr>=0){path.push_back(tr);tr=traces[tr].parent;}reverse(path.begin(),path.end());string out;bool first=true;
 for(int q:path){const Trace&z=traces[q];const Cand&c=m.cand[z.ci];for(int t=0;t<c.len;t++){if(!first)out+=' ';first=false;uint32_t w=m.targetPool[c.off+t];if(w==0){int sx=min<int>(z.st,n-1);out+=raw[sx];}else if(w<m.tv.tok.size())out+=m.tv.tok[w];}}
 if(out.empty())return string(".");return out;
 }
};

int main(){ios::sync_with_stdio(false);cin.tie(nullptr);if(getenv("ALIGN_TAU"))alignTau=max(0.0,atof(getenv("ALIGN_TAU")));if(getenv("NULL_PRIOR"))nullPrior=max(1e-4,atof(getenv("NULL_PRIOR")));string test=getenv("TEST_DIR")?getenv("TEST_DIR"):"/data/test";Model model;model.load("/data/train/source.de","/data/train/reference.en");bool adddev=(test!="/data/dev"&&test!="/data/dev/"&&ifstream("/data/dev/source.de").good()&&ifstream("/data/dev/reference.en").good());if(adddev){model.load("/data/dev/source.de","/data/dev/reference.en");cerr<<"Development bitext included in final fit.\n";}model.fit();auto lines=read_lines(test+"/source.de");ofstream out("/output/predictions.en");if(!out){cerr<<"Cannot create /output/predictions.en\n";return 2;}Decoder dec(model);for(size_t i=0;i<lines.size();i++){string p=dec.decode(lines[i]);out<<p<<'\n';if((i+1)%1000==0)cerr<<"Decoded "<<i+1<<" segments\n";}out.close();cerr<<"Output lines="<<lines.size()<<"\n";return 0;}
