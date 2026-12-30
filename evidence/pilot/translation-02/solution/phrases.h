#pragma once
#include "secondary.h"
struct Counts{
 Map pairs;
 VI cd,ce,best;
 void init(const Corpus&z){
  cd.resize(z.de.n());ce.resize(z.esize);best.resize(z.de.n());
  pairs.init(1<<21);
  auto add=[&](int a,int b){cd[a]++;ce[b]++;int f=++pairs[keypair(a,b)];if(b&&(!best[a]||pairs.get(keypair(a,best[a]))<f))best[a]=b;};
  for(int i=0;i<(int)z.tx.size();i++){
   const auto&x=z.tx[i],&y=z.ty[i];VI dx(x.size()),dy(y.size());
   for(auto [a,b]:z.al[i]){dx[a]++;dy[b]++;add(x[a],y[b]);}
   for(int a=0;a<(int)x.size();a++)if(!dx[a])add(x[a],0);
   for(int b=0;b<(int)y.size();b++)if(!dy[b])add(0,y[b]);
  }
 }
};
struct Occ{
 int x,y,s;
 uint8_t a,b,c,d; // inclusive
 uint8_t back,front;
 bool operator<(Occ const&o)const{return x==o.x?y<o.y:x<o.x;}
};
struct Orient{
 int r[8]{};
 void add(Occ const&o){++r[o.back];++r[4+o.front];}
};
// classify previous/next target context relative to x[a..b]
static int orient(int a,int b,int c,int dir,vector<Span>const&x,vector<Span>const&y){
 int n=x.size(),m=y.size();
 int p=c+dir;
 while(p>=0&&p<m&&y[p].b<0)p+=dir;
 int l=p<0?-1:p==m?n:y[p].a;
 int r=p<0?-1:p==m?n:y[p].b;
 if(r<a){int i=a-1;while(i>r&&x[i].b<0)i--;if(i==r)return dir<0?0:1;return dir<0?2:3;}
 if(l>b){int i=b+1;while(i<l&&x[i].b<0)i++;if(i==l)return dir>0?0:1;return dir>0?2:3;}
 return 3;
}
struct PhraseTable{
 Secondary aux;
 struct EdgeIndex{
  VI a;
  int count(int l,int r,int code)const{
   auto range=equal_range(a.begin()+l,a.begin()+r,code);return range.second-range.first;
  }
  void fill(const Corpus&z,const vector<Occ>&v,int l,int r){
   int o=a.size();
   for(int i=l;i<r;i++){
    auto &t=v[i];auto&x=z.tx[t.s];
    int j=t.a?x[t.a-1]:1,k=t.b+1<(int)x.size()?x[t.b+1]:2;
    a.push_back(j);a.push_back(200000+k);a.push_back(400000+z.dc[j]);a.push_back(400200+z.dc[k]);
   }
   sort(a.begin()+o,a.end());
  }
 };
 vector<EdgeIndex> bound;
 struct Conditions{
  int code[4],freq[4];
  int size=0;
 };
 Conditions condition(const Corpus&z,int src,const VI&x,int i,int j)const{
  Conditions t{};auto&tab=bound[src];
  if(tab.a.empty())return t;
  int a=i?x[i-1]:1,b=j<(int)x.size()?x[j]:2;
  t.code[0]=a;t.code[1]=200000+b;t.code[2]=400000+z.dc[a];t.code[3]=400200+z.dc[b];
  t.size=cd[src];for(int q=0;q<4;q++)t.freq[q]=tab.count(0,4*t.size,t.code[q]);
  return t;
 }
 void boundary(Feats&f,const Phrase&p,int src,const Conditions&c)const{
  if(!c.size||!p.to)return;
  auto&tab=bound[src];
  for(int i=0;i<=1;i++){
   int n=c.freq[i+2];if(!n)continue;
   int m=tab.count(p.from,p.to,c.code[i+2]);
   f[CLBND]+=clamp(logf((m*float(c.size)/n+7)/(p.count+7)),-2.5f,3.f);
   if(c.freq[i]){
    int k=tab.count(p.from,p.to,c.code[i]);
    f[WRBND]+=clamp(logf((k*float(n)/c.freq[i]+5)/(m+5)),-2.5f,3.f);
   }
  }
 }

 Map source;
 vector<vector<Phrase>> trans;
 vector<vector<Occ>> occ;
 vector<Orient> global;
 VI cd,ce;
 Counts count;
 void collect(const VV&v){
  for(auto&s:v)for(int i=0;i<(int)s.size();i++){
   u64 h=0;for(int j=i;j<min((int)s.size(),i+P);j++){
    h=fold(h,s[j]);int&t=source[h];if(!t)t=source.n;
   }
  }
 }
 void extract(const Corpus&z){
  Map target(1<<23);ce.push_back(0);
  for(int s=0;s<(int)z.tx.size();s++){
   auto&u=z.tx[s];auto&v=z.ty[s];int n=u.size(),m=v.size();
   if(max(n,m)>250||min(n,m)*3+3<max(n,m)||z.al[s].empty())continue;
   vector<Span>x(n),y(m);for(auto [a,b]:z.al[s])x[a].add(b),y[b].add(a);
   for(int a=0;a<n;a++){
    int l=m,r=-1;u64 h=0;
    for(int b=a;b<min(a+P,n);b++){
     h=fold(h,u[b]);l=min(l,x[b].a);r=max(r,x[b].b);
     if(r<0)continue;if(r-l>=P)break;
     bool ok=true;
     for(int i=l;i<=r;i++)if(y[i].a<a||y[i].b>b){ok=false;break;}
     if(!ok)continue;
     int src=source.get(h);
     for(int c=l;c>=max(0,r+1-P)&&(c==l||y[c].b<0);c--){
      u64 t=0;for(int i=c;i<r;i++)t=fold(t,v[i]);
      int back=0;if(src)back=orient(a,b,c,-1,x,y);
      for(int d=r;d<min(c+P,m)&&(d==r||y[d].b<0);d++){
       t=fold(t,v[d]);int&trg=target[t];if(!trg)trg=ce.size(),ce.push_back(0);ce[trg]++;
       if(!src)continue;
       int fw=orient(a,b,d,1,x,y);
       Occ o{src,trg,s,(uint8_t)a,(uint8_t)b,(uint8_t)c,(uint8_t)d,(uint8_t)back,(uint8_t)fw};
       occ[src].push_back(o);global[src].add(o);cd[src]++;
      }
     }
    }
   }
  }
  msg("extracted",target.n,accumulate(cd.begin(),cd.end(),0));
 }
 void ro(Phrase&ph,int src,const Orient&ori){
  // hierarchically smooth to source-phrase and pooled counts
  const float prior[]={.70,.085,.115,.10};
  for(int i=0;i<8;i++){
   float q=(global[src].r[i]+prior[i%4]*5)/(cd[src]+5);
   float p=(ori.r[i]+q*5)/(ph.count+5);
   (i<4?ph.back:ph.fwd)[i%4]=logf(p);
  }
 }
 void lex(Phrase&ph,const Corpus&z,Occ const&o){
  int s=o.s;auto&x=z.tx[s];auto&y=z.ty[s];float u[P]{},v[P]{};int nx[P]{},ny[P]{};
  for(auto [a,b]:z.al[s])if(o.a<=a&&a<=o.b){
   int j=a-o.a,k=b-o.c;ph.link[j]|=1<<k;
   float r=count.pairs.get(keypair(x[a],y[b]));
   u[j]+=r/count.ce[y[b]];nx[j]++;
   v[k]+=r/count.cd[x[a]];ny[k]++;
  }
  auto &f=ph.f;
  for(int j=0;j<=o.b-o.a;j++){
   if(!nx[j])f[UN_X]++,f[LEX_R]+=logf(float(count.pairs.get(keypair(x[o.a+j],0)))/count.ce[0]);
   else f[LEX_R]+=logf(u[j]/nx[j]);
  }
  for(int k=0;k<=o.d-o.c;k++){
   if(!ny[k])f[UN_Y]++,f[LEX_F]+=logf(float(count.pairs.get(keypair(0,y[o.c+k])))/count.cd[0]);
   else f[LEX_F]+=logf(v[k]/ny[k]);
  }
 }
 void gather(const Corpus&z,int src){
  auto &v=occ[src];sort(v.begin(),v.end());
  auto&tr=trans[src];
  auto&tab=bound[src];
  bool use=(v.size()>=8);
  if(use){tab.a.reserve(8*v.size());tab.fill(z,v,0,v.size());}
  for(int l=0,r;l<(int)v.size();l=r){
   auto&o=v[l];int t=o.y;r=l;Orient ori;
   while(r<(int)v.size()&&v[r].y==t)ori.add(v[r++]);
   Phrase ph{};ph.count=r-l;ph.len=o.d+1-o.c;
   for(int i=0;i<ph.len;i++)ph.words[i]=z.ty[o.s][i+o.c];
   auto&f=ph.f;
   f[PHRASES]=1;f[SINGLE]=ph.count==1;f[WORDS]=ph.len;
   f[T_F]=logf(float(ph.count)/cd[src]);f[T_R]=logf(float(ph.count)/ce[t]);
   ro(ph,src,ori);lex(ph,z,o);
   if(use){ph.from=tab.a.size();tab.fill(z,v,l,r);ph.to=tab.a.size();}
   enrich(ph,z,z.tx[o.s],o.a,o.b+1);
   tr.push_back(ph);
  }
  if(tr.size()>300){
   auto sortkey=[](const Phrase&t){return logf(float(t.count))*1.4f+t.f[T_R]*.3f+t.f[LEX_F]*.18f+t.f[LEX_R]*.2f+.2f*t.len;};
   nth_element(tr.begin(),tr.begin()+300,tr.end(),[&](auto&a,auto&b){return sortkey(a)>sortkey(b);});tr.resize(300);
  }
  tr.shrink_to_fit();vector<Occ>().swap(v);
 }
 void enrich(Phrase&ph,const Corpus&z,const VI&x,int a,int b){
  for(int j=0;j<ph.len;j++){
   int y=ph.words[j],d=0;
   for(int i=a;i<b;i++)if(ph.link[i-a]&(1<<j)){d=x[i];break;}
   int u=ph.pairs[j]=aux.pairs.get(keypair(d,y));int v=ph.group[j]=aux.groups.get(keypair(d?z.dc[d]+1:0,z.ec[y]+1));
   ph.f[BI]+=.84f*(z.wl.step(0,y).lm-aux.bi.step(0,u).lm);
   ph.f[BIC]+=.84f*(z.cl.step(0,z.ec[y]).lm-aux.bic.step(0,v).lm);
  }
 }
 // Supply empty translations when supported by observed null alignments,
 // and singleton lexical alternatives for underrepresented source types.
 void backoff(Corpus&z){
  int eps=0,extra=0;
  vector<VI> labels(z.de.n());
  for(int i=0;i<count.pairs.m;i++)if(count.pairs.keys[i]){
   auto h=count.pairs.keys[i];int a=h>>32,y=(u32)h;
   if(!a||!y||z.de.cnt[a]>16||!z.de.cnt[a])continue;
   int f=count.pairs.values[i];
   if(f>=2||f*3>=z.de.cnt[a])labels[a].push_back(y);
  }
  for(int x=3;x<z.dsize;x++){
   int id=source.get(fold(0,x));if(!id)continue;
   int k=count.pairs.get(keypair(x,0));
   if(k>=3&&k*18>=count.cd[x]){
    Phrase ph{};ph.count=k;
    auto&f=ph.f;f[PHRASES]=f[DEL]=f[UN_X]=1;
    f[T_F]=logf((float)k/max(cd[id],count.cd[x]));
    f[LEX_R]=logf((float)k/count.ce[0]);f[T_R]=f[LEX_R]*.45f;
    ph.count=1;Orient ori;ro(ph,id,ori);ph.count=k;
    trans[id].push_back(ph);eps++;
   }
   for(int y:labels[x]){
    if(any_of(trans[id].begin(),trans[id].end(),[y](auto&p){return p.len==1&&p.words[0]==y;}))continue;
    int cnt=count.pairs.get(keypair(x,y));
    if(cnt<3&&z.en.cnt[y]>7000)continue;
    Phrase ph{};ph.count=1;Orient ori;ro(ph,id,ori);
    ph.count=cnt;ph.len=1;ph.words[0]=y;ph.link[0]=1;auto&f=ph.f;
    f[WORDS]=f[LEXBACK]=f[PHRASES]=1;f[SINGLE]=cnt==1;
    f[LEX_F]=logf(float(cnt)/count.cd[x]);f[LEX_R]=logf(float(cnt)/count.ce[y]);
    f[T_F]=logf(float(cnt)/max(count.cd[x],cd[id]));f[T_R]=f[LEX_R];
    f[UNIG]=z.wl.step(0,y).lm;enrich(ph,z,VI{x},0,1);trans[id].push_back(ph);extra++;
   }
  }
  msg("backoffs",eps,extra);
 }
 void init(Corpus&z){
  aux.train(z);
  source.init(1<<20);collect(z.dev);collect(z.test);int N=source.n+1;
  msg("queries",N);bound.resize(N);occ.resize(N);trans.resize(N);global.resize(N);cd.resize(N);
  count.init(z);extract(z);
  #pragma omp parallel for schedule(dynamic,32)
  for(int src=1;src<N;src++)if(cd[src])gather(z,src);
  int add=0;
  for(int a=3;a<z.de.n();a++){
   int j=source.get(fold(0,a));if(!j||!trans[j].empty())continue;
   Phrase ph{};ph.count=1;ph.link[0]=1;ph.len=1;ph.f[WORDS]=1;ph.f[PHRASES]=1;
   int w=count.best[a];
   if(!w||z.en.ids.count(z.de.word[a]))w=z.en.add(z.de.word[a]);
   ph.words[0]=w;z.ec.resize(z.en.n());enrich(ph,z,VI{a},0,1);Orient ori;ro(ph,j,ori);trans[j].push_back(ph);add++;
  }
  z.ec.resize(z.en.n());
  int np=0;
  for(auto&v:trans){np+=v.size();for(auto&t:v)for(int i=0;i<t.len;i++)t.f[UNIG]+=z.wl.step(0,t.words[i]).lm;}
  msg("phrase table",np,"fallbacks",add);
 }
};
