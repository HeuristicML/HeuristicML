#include "table.h"
namespace {
struct Lex {
 struct Count {U n;float ef,fe;};
 Flat<Count> a;
 vector<U> f,e;
 void train(const Corpus& c,const Bitext& align){
  a.init(1<<19);f.resize(c.str.size());e=f;
  for(U l=0;l<align.size();l++){
   for(auto [i,j]:align[l]){
    U x=i<0?0:c.src[l][i],y=j<0?0:c.tgt[l][j];
    ++a[pairKey(x,y)].n;f[x]++;e[y]++;
   }
  }
  for(auto& x:a.a)if(x.k){auto& v=x.v;v.ef=(float)v.n/f[x.k>>32];v.fe=(float)v.n/e[U(x.k)];}
  msg()<<"lex types "<<a.sz<<"\n";
 }
};
struct Occ {
 L h;U id;uint16_t i,j;uint8_t len,b,fw;
 float ef,fe;
 bool operator<(const Occ& y)const{return h<y.h;}
};
struct Range {
 int l=INT_MAX,r=-1;
 void add(int x){l=min(x,l);r=max(x,r);}
 void add(Range b){l=min(l,b.l);r=max(r,b.r);}
 bool empty()const{return r<l;}
};
struct Info {
 Range r;
 float lex=0;int n=0;
 void add(int j,float p){if(j>=0)r.add(j);lex+=p;n++;}
 void finish(){lex=log(max(1.e-9f,lex/max(n,1)));}
};
// Minimal consistent phrase plus all unaligned extensions, with word-based
// MSD orientations relative to previous/next target neighbors.
template<class Func>
void extract(const Str& s,const Str& t,const Alignment& ali,const Lex& lex,Func add){
 int n=s.size(),m=t.size();
 vector<Info> x(n),y(m);
 for(auto [i,j]:ali){
  auto w=lex.a.get(pairKey(i<0?0:s[i],j<0?0:t[j]));
  if(i>=0)x[i].add(j,w.fe);
  if(j>=0)y[j].add(i,w.ef);
 }
 for(auto& a:x)a.finish();
 for(auto& b:y)b.finish();
 for(int i=0;i<n;i++){
  Range span;
  L hs=0;float inv=0;
  for(int k=i;k<min(n,i+MAXPH);k++){
   span.add(x[k].r);hs=extend(hs,s[k]);inv+=x[k].lex;
   if(span.empty())continue;
   if(span.r-span.l>=MAXPH)break;
   Range back;
   for(int j=span.l;j<=span.r;j++)back.add(y[j].r);
   if(back.l<i||back.r>k)continue;
   int p=i-1,q=k+1,r=span.l-1,z=span.r+1;
   while(p>=0&&x[p].r.empty())--p;
   while(q<n&&x[q].r.empty())++q;
   while(r>=0&&y[r].r.empty())--r;
   while(z<m&&y[z].r.empty())++z;
   uint8_t b=r<0?(p<0?0:2):y[r].r.r==p?0:y[r].r.l==q?1:2;
   uint8_t fw=z==m?(q==n?0:2):y[z].r.l==q?0:y[z].r.r==p?1:2;
   for(int j=span.l;j>r&&j>span.r-MAXPH;j--){
    L ht=0;float dir=0;
    for(int u=j;u<min(z,j+MAXPH);u++){
     dir+=y[u].lex;ht=extend(ht,t[u]);
     if(u>=span.r)add(hs,ht,i,j,u-j+1,b,fw,dir,inv);
    }
   }
  }
 }
}
}
void Table::build(const Corpus& c,const Bitext& align){
 Lex lex;lex.train(c,align);
 idx.init(1<<19);dict.resize(1);
 for(auto& s:c.test)for(int i=0;i<(int)s.size();i++){
  L h=0;
  for(int k=i;k<min((int)s.size(),i+MAXPH);k++){
   h=extend(h,s[k]);U& a=idx[h];if(!a){a=dict.size();dict.emplace_back();}
  }
 }
 msg()<<"filter size "<<dict.size()<<"\n";
 vector<vector<Occ>> occs(dict.size());
 Flat<U> total(1<<22);L raw=0,kept=0;
 for(U l=0;l<align.size();l++){
  extract(c.src[l],c.tgt[l],align[l],lex,[&](L hs,L ht,int i,int j,int len,uint8_t b,uint8_t fw,float ef,float fe){
   ++total[ht];++raw;
   U id=idx.get(hs);
   if(id){occs[id].push_back({ht,l,uint16_t(i),uint16_t(j),uint8_t(len),b,fw,ef,fe});++kept;}
  });
 }
 msg()<<"extracted "<<raw<<", target types "<<total.sz<<", kept "<<kept<<"\n";
 float sm=.65f,gt=.35f;
 int64_t sz=0;
 #pragma omp parallel for schedule(dynamic,32) reduction(+:sz)
 for(U i=1;i<occs.size();i++){
  auto& o=occs[i];if(o.empty())continue;
  sort(o.begin(),o.end());
  float B[3]={2.4f,.25f,.35f},F[3]={2.4f,.25f,.35f};
  for(auto& x:o)B[x.b]++,F[x.fw]++;
  float m=o.size()+3;
  for(U k=0,r;k<o.size();k=r){
   auto& h=o[k];
   Option p;
   p.len=h.len;copy_n(c.tgt[h.id].data()+h.j,p.len,p.t);
   for(int z=0;z<3;z++){
    p.b[z]=sm*(.75*B[z]/m+.25*(z?.10:.80));
    p.f[z]=sm*(.75*F[z]/m+.25*(z?.10:.80));
   }
   double ef=0,fe=0;
   for(r=k;r<o.size()&&o[r].h==h.h;r++){
    p.b[o[r].b]++;p.f[o[r].fw]++;
    ef+=o[r].ef;fe+=o[r].fe;
   }
   // Word links for the representative occurrence
   U rep=k;float best=BAD;
   for(U z=k;z<r;z++){
    float q=o[z].ef+o[z].fe;
    if(q>best)best=q,rep=z;
   }
   auto& ex=o[rep];
   for(auto [u,v]:align[ex.id])if(v>=ex.j&&v<ex.j+ex.len&&u>=ex.i&&u<ex.i+MAXPH)
    p.ali|=1ULL<<((u-ex.i)*8+v-ex.j);
   float cnt=r-k;
   for(float& b:p.b)b=log(b/(cnt+sm));
   for(float& f:p.f)f=log(f/(cnt+sm));
   p.base[EF]=log((cnt-gt)/o.size());
   p.base[FE]=log((cnt-gt)/total.get(h.h));
   p.base[LEXEF]=ef/cnt;
   p.base[LEXFE]=fe/cnt;
   p.base[WORD]=p.len;
   p.base[PHRASE]=1;
   p.base[SINGLE]=cnt==1;
   dict[i].push_back(p);
  }
  sz+=dict[i].size();
  vector<Occ>().swap(o);
 }
 msg()<<"options "<<sz<<"\n";
 // Unigram fallback: start with a copy option if no phrase
 for(auto& s:c.test)for(U w:s){
  U a=idx.get(extend(0,w));auto& d=dict[a];
  if(!d.empty())continue;
  Option p;p.ali=1;p.len=1;p.t[0]=w;
  p.b=p.f={log(.76f),log(.1f),log(.14f)};
  p.base[WORD]=p.base[PHRASE]=1;
  d.push_back(p);
 }
}
