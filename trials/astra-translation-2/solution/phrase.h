#pragma once
#include "common.h"
#include "features.h"
#include "lm.h"

struct Lexicon {
 struct Lex {float c=0,ef=0,fe=0;};
 Dict<Lex>counts;VF cx,cy;
 void build(){
  cx.assign(src.size(),0);cy.assign(tgt.size(),0);counts.alloc(1200000);
  auto link=[this](int x,int y){counts[ij(x,y)].c++;cx[x]++;cy[y]++;};
  for(const auto&p:train){
   const auto&a=p.a;
   VI dx(p.x.size()),dy(p.y.size());
   for(auto [i,j]:a){dx[i]++;dy[j]++;link(p.x[i],p.y[j]);}
   for(int i=0;i<(int)dx.size();i++)if(!dx[i])link(p.x[i],0);
   for(int j=0;j<(int)dy.size();j++)if(!dy[j])link(0,p.y[j]);
  }
  for(auto&it:counts.tab)if(it.k){
   auto &a=it.v;int x=it.k>>32,y=u32(it.k);
   a.ef=a.c/cx[x];a.fe=a.c/cy[y];
  }
  fprintf(stderr,"[%.2f] lexicon %zu pairs\n",now(),counts.n);
 }
 void fill(Opt&o,const int*x,int n)const{
  int m=o.y.size();float v=0,w=0;
  int dx[32]={},dy[32]={};float sx[32]={},sy[32]={};
  for(auto[i,j]:o.a){
   auto&z=*counts.get(ij(x[i],o.y[j]));
   dx[i]++;dy[j]++;sx[i]+=z.fe;sy[j]+=z.ef;
  }
  for(int i=0;i<n;i++)v+=logf(max(1e-8f,dx[i]?sx[i]/dx[i]:counts.at(ij(x[i],0)).fe));
  for(int j=0;j<m;j++)w+=logf(max(1e-8f,dy[j]?sy[j]/dy[j]:counts.at(ij(0,o.y[j])).ef));
  o.f[Lfe]=v;o.f[Lef]=w;
 }
};
Lexicon lex;

// Consistent alignment rectangles and all their admissible null extensions.
struct Ranges {
 int n,m;
 VI lo,hi,l,r;
 void set(const Pair&p){n=p.x.size();m=p.y.size();lo.assign(n,m);hi.assign(n,-1);l.assign(m,n);r.assign(m,-1);
  for(auto[i,j]:p.a){lo[i]=min(lo[i],j);hi[i]=max(hi[i],j);l[j]=min(l[j],i);r[j]=max(r[j],i);}
 }
 template<class F>void extract(int maxx,int maxy,F visit) const {
  for(int a=0;a<n;a++){
   int s=m,t=-1;
   for(int b=a;b<min(a+maxx,n);b++){
    s=min(s,lo[b]);t=max(t,hi[b]);if(t<0)continue;if(t-s>=maxy)break;
    bool ok=true;
    for(int j=s;j<=t;j++){
     if(l[j]<a){ok=false;b=n;break;}
     if(r[j]>b){ok=false;break;}
    }
    if(!ok)continue;
    for(int i=s;i>=0&&t-i<maxy&&(i==s||r[i]<0);i--)
     for(int j=t;j<m&&j-i<maxy&&(j==t||r[j]<0);j++)visit(a,b+1,i,j+1);
   }
  }
 }
 void orient(int a,int b,int i,int j,int &before,int &after)const{
  int x=a-1;while(x>=0&&hi[x]<0)x--;
  int y=b;while(y<n&&hi[y]<0)y++;
  int k=i-1;while(k>=0&&r[k]<0)k--;
  before=(k<0?x<0:r[k]==x)?0:((k>=0&&l[k]==y)?1:2);
  k=j;while(k<m&&r[k]<0)k++;
  after=(k==m?y==n:l[k]==y)?0:((k<m&&r[k]==x)?1:2);
 }
};
struct Translations {
 // opt[0] after ordering by score is the top-ranked option
 vector<Opt>opts;
 vector<Opt*> order;
 int total=0,raw=0,b[3]={},d[3]={};
};
struct PhraseTable {
 int maxx=7,maxy=7;
 vector<Translations> tr;
 Dict<int> xids;
 struct Stat {
  u64 y; int occ=0;int st[6]={};
  int idx;uint16_t a,b,i,j;
 };
 void register_x(const VI&x){
  for(int a=0;a<(int)x.size();a++){
   u64 h=0;for(int b=a;b<min((int)x.size(),a+maxx);b++){
    h=step(h,x[b]);int &id=xids[h];if(!id){id=tr.size();tr.emplace_back();}
   }
  }
 }
 void fit(){
  maxx=cfg.I("maxx",7);maxy=cfg.I("maxy",7);
  tr.emplace_back();
  for(auto&p:query)register_x(p.x);
  tick("registered input phrases");
  vector<Stat> pts;Dict<int> xyids,cy;
  cy.alloc(9000000);xyids.alloc(1200000);
  pts.emplace_back();Ranges rg;long all=0;
  for(int t=0;t<(int)train.size();t++){
   auto&p=train[t];
   for(int a=0;a<p.x.size();a++){
    u64 h=0;for(int b=a;b<min((int)p.x.size(),a+maxx);b++){
     h=step(h,p.x[b]);int x=xids.at(h);if(!x)break;tr[x].raw++;
    }
   }
   rg.set(p);
   rg.extract(maxx,maxy,[&](int a,int b,int i,int j){
    ++all;
    u64 hy=hseq(&p.y[i],j-i);cy[hy]++;
    int x=xids.at(hseq(&p.x[a],b-a));if(!x)return;
    int&ix=xyids[step(hy,x)];
    if(!ix){ix=pts.size();pts.push_back({hy,0,{},t,uint16_t(a),uint16_t(b),uint16_t(i),uint16_t(j)});}
    Stat&s=pts[ix];s.occ++;
    int prev,next;rg.orient(a,b,i,j,prev,next);
    s.st[prev]++;s.st[3+next]++;
    Translations &q=tr[x];q.total++;q.b[prev]++;q.d[next]++;
   });
  }
  fprintf(stderr,"[%.2f] extracted %ld, %zu tgts, kept %zu pairs for %zu possible src\n",now(),all,cy.n,pts.size()-1,tr.size()-1);
  float disc=cfg.F("disc",0);
  // English and German directional scores, lexicalized reordering.
  for(int it=1;it<(int)pts.size();it++){
   auto&s=pts[it];auto&p=train[s.idx];int a=s.a,b=s.b,i=s.i,j=s.j;
   int x=xids.at(hseq(&p.x[a],b-a));auto&q=tr[x];
   int ty=cy.at(s.y);
   Opt o;o.y.assign(p.y.begin()+i,p.y.begin()+j);
   for(auto[u,v]:p.a)if(a<=u&&u<b)o.a.emplace_back(u-a,v-i);
   lex.fill(o,&p.x[a],b-a);
   o.f[Pef]=logf((s.occ-disc)/q.total);o.f[Pfe]=logf((s.occ-disc)/ty);
   o.f[PP]=1;o.f[WP]=j-i;o.f[Single]=s.occ==1;
   o.f[XMarg]=logf(float(q.total)/max(1,q.raw));
   o.f[Discount]=logf(1+1.f/s.occ);
   o.f[ExtraS]=logf(min(3000.f,float(s.occ))+.5f);
   for(int k=0;k<3;k++){
    float prior=k==0?.7f:k==1?.08f:.22f;
    auto smooth=[&](int n,int c){float back=(n+prior*5)/(q.total+5);
     return logf((c+(back*2.f+prior*.5f))/(s.occ+2.5f));};
    o.b[k]=smooth(q.b[k],s.st[k]);o.d[k]=smooth(q.d[k],s.st[k+3]);
   }
   o.count=clamp(s.occ,1,65535);
   q.opts.push_back(move(o));
  }
  int miss=0,tot=0;
  if(cfg.I("fallback",0))for(auto&it:lex.counts.tab)if(it.k){
   int x=it.k>>32,y=u32(it.k);if(!x||!y)continue;int t=xids.at(x);if(!t||tr[t].total>0)continue;
   auto&q=tr[t];Opt o;o.y={y};o.a={{0,0}};
   o.f[WP]=1;o.f[PP]=1;o.f[Unknow]=.95f;
   o.f[Pef]=logf(it.v.ef);o.f[Pfe]=logf(it.v.fe);
   o.f[Lef]=o.f[Pef];o.f[Lfe]=o.f[Pfe];
   for(int k=0;k<3;k++)o.b[k]=o.d[k]=logf(k==0?.7f:k==1?.08f:.22f);
   q.opts.push_back(move(o));
  }
  for(auto&p:query)for(int x:p.x){
   ++tot;auto&q=tr[xids.at(x)];
   if(q.opts.empty()){
    Opt o;o.y={copy_id[x]};o.a={{0,0}};
    o.f[WP]=1;o.f[PP]=1;o.f[Unknow]=1;
    for(int k=0;k<3;k++)o.b[k]=o.d[k]=logf(k==0?.7f:k==1?.08f:.22f);
    q.opts.push_back(move(o));
   }
   if(q.opts[0].f[Unknow])miss++;
  }
  if(cfg.I("delete"))for(int x=WBase;x<src.size();x++){
   int t=xids.at(x);if(!t)continue;
   auto a=lex.counts.at(ij(x,0));
   if(a.c<3||a.ef<.035f)continue;
   Opt o;o.f[NullWord]=1;o.f[Pef]=logf(a.ef);o.f[Pfe]=logf(a.fe);o.f[Lfe]=o.f[Pfe];o.f[PP]=1;
   for(int k=0;k<3;k++)o.b[k]=o.d[k]=logf(k==0?.7f:k==1?.08f:.22f);
   tr[t].opts.push_back(move(o));
  }
  fprintf(stderr,"[%.2f] unknown %d / %d\n",now(),miss,tot);
 }
 void score(){
  int nopt=cfg.I("nopt",25);
  for(auto&q:tr)if(!q.opts.empty()){
   q.order.clear();
   for(auto&o:q.opts){
    o.f[Uni]=0;int s=0,r=0;float l=0,cl=0;
    if(ty.k)o.f[CLm]=0;
    for(int y:o.y){l+=lm.advance(s,y);o.f[Uni]+=loguni[y];
     if(ty.k){cl+=clm.advance(r,ty.c[y]);o.f[CLm]+=class_mix*ty.word[y];}
    }
    o.pre=dot(o.f,W);
    o.isolated=l;
    float ro=.8f*(W[Ob]*o.b[0]+W[Of]*o.d[0]);
    o.est=o.pre+W[Lm]*l+W[CLm]*cl+ro;
    q.order.push_back(&o);
   }
   auto score=[](const Opt*a){return a->pre+.45f*(a->est-a->pre);};
   sort(q.order.begin(),q.order.end(),[&](const Opt*a,const Opt*b){return score(a)>score(b);});
   if(q.order.size()>nopt)q.order.resize(nopt);
  }
  tick("translation options scored");
 }
};
PhraseTable table;
