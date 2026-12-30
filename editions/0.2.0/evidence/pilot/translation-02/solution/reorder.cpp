#include "forest.h"
#include "perm.h"
using forest::Row;
const int RAD=19;
struct Wstat{
 int count=0;
 int leap[4]{};
 void add(int a,int b){count++;leap[0]+=a>0;leap[1]+=a>1;leap[2]+=b>0;leap[3]+=b>1;}
};
struct Attributes{
 int cl=0,name=0,freq=0,suf=0,suf2=0,punc=0;
 int l1=0,l2=0,r1=0,r2=0;
};
struct Context{
 int dl=0,dr=0; // distance to clause edge
 int cl=0,cr=0;
 int verbs=0,verbr=0;
};
struct Sent{
 int n;
 vector<Attributes>a;
 vector<Context> ctx;
 const Attributes&at(int j)const{return a[clamp(j+1,0,n+1)];}
 const Context&ct(int j)const{return ctx[clamp(j+1,0,n+1)];}
 void make(const VI&s,const vector<Attributes>&v){
  n=s.size();a.resize(n+2);ctx.resize(n+2);a[0]=v[1];a[n+1]=v[2];
  for(int i=0;i<n;i++)a[i+1]=v[s[i]];
  for(int i=1;i<=n;i++){
   ctx[i].dl=a[i-1].punc?0:ctx[i-1].dl+1;
   ctx[i].cl=a[i-1].punc?a[i-1].name:ctx[i-1].cl;
   ctx[i].verbs=a[i-1].punc?0:max(ctx[i-1].verbs,a[i-1].l1);
  }
  for(int i=n;i>=1;i--){
   ctx[i].dr=a[i+1].punc?0:ctx[i+1].dr+1;
   ctx[i].cr=a[i+1].punc?a[i+1].name:ctx[i+1].cr;
   ctx[i].verbr=a[i+1].punc?0:max(ctx[i+1].verbr,a[i+1].l1);
  }
 }
 // mode 0=break, 1=arc, 2=inversion
 template<bool record=false> inline void features(int i,int j,int mode,Row&z,VI*cats=nullptr)const{
  int k=0;
  auto cat=[&](int c){if(record)cats->push_back(1);z.x[k++]=c;};
  auto num=[&](int c){if(record)cats->push_back(0);z.x[k++]=c;};
  int delta=j-i;
  if(mode)num(delta+RAD);
  int l=min(i,j),r=max(i,j);
  num(l+1);num(n-r);
  for(int h:{i,j}){
   auto&w=at(h);auto&c=ct(h);
   cat(w.cl);cat(w.name);cat(w.suf);cat(w.suf2);num(w.freq);num(w.punc);
   num(w.l1);num(w.l2);num(w.r1);num(w.r2);
   num(c.dl);num(c.dr);cat(c.cl);num(c.verbs);num(c.verbr);
   for(int d=-2;d<=2;d++)if(d&&(mode||(h==i?d<0:d>0))){
    auto&u=at(h+d);cat(u.cl);cat(u.name);
    if(abs(d)==1){num(u.l1);num(u.r1);cat(u.suf);num(u.freq);}
   }
   if(!mode){cat(at(h+(h==i?-3:3)).cl);cat(at(h+(h==i?-4:4)).cl);}
  }
  if(mode){
   int vl=0,vr=0,vs=0,vc=0,pu=0,puc=0,maxname=0,maxcl=0,m=0;
   for(int q=l+1;q<r;q++){
    auto&w=at(q);
    if(w.punc)pu++,puc=w.name;
    if(w.l1>vl)vl=w.l1,maxname=w.name,maxcl=w.cl;
    vr=max(vr,w.r1);vs+=w.l2;vc+=w.l1>65;
    m=max(m,w.freq);
   }
   num(vl);num(vr);num(min(255,vs));num(vc);num(m);cat(maxname);cat(maxcl);num(pu);cat(puc);
   num(ct(l).dr==r-l-1);num(ct(r).dl==r-l-1);
  }
  if(record)assert(k<=forest::MAXF);
 }
};
struct Trainer{
 const Corpus &z;
 vector<Attributes> attrs;
 forest::Forest model[3];
 // non-events are uniformly subsampled for skip arcs and inversions
 const float neg[3]={1.f,.075f,.12f};
 Trainer(const Corpus&z):z(z){}
 VI ranks(int len,int num){
  unordered_map<string,int>f,r;
  auto substr=[&](string w){return (int)w.size()<len||len==0?w:w.substr(w.size()-len);};
  for(int i=3;i<z.dsize;i++)f[substr(z.de.word[i])]+=z.de.cnt[i];
  vector<pair<int,string>> a;
  for(auto&p:f)a.push_back({-p.second,p.first});sort(a.begin(),a.end());
  for(int i=0;i<num;i++)r[a[i].second]=i+1;
  VI v;for(auto&w:z.de.word)v.push_back(r[substr(w)]);
  return v;
 }
 void init(VV&order){
  vector<Wstat> word(z.de.n()),cl(256);
  for(int s=0;s<(int)z.tx.size();s++){
   auto&x=z.tx[s];int n=x.size();vector<Span>p(n);for(auto a:z.al[s])p[a.d].add(a.e);
   auto seq=project(p);VI pos(n);for(int j=0;j<n;j++)pos[seq[j]]=j;
   for(int i=0;i<n;i++){
    int l=0,r=0;
    for(int j=0;j<i;j++)l+=pos[j]>pos[i];
    for(int j=i+1;j<n;j++)r+=pos[j]<pos[i];
    int a=x[i];word[a].add(l,r);cl[z.dc[a]].add(l,r);
   }
   order.emplace_back(move(pos));
  }
  auto id=ranks(0,155),e2=ranks(2,120),e3=ranks(3,150);
  attrs.resize(z.de.n());
  for(int i=0;i<z.de.n();i++){
   auto&u=word[i];auto&g=cl[z.dc[i]];auto&a=attrs[i];
   a.freq=round(log(1.+u.count)*4);a.cl=z.dc[i];a.name=id[i]?id[i]:156+a.cl;a.suf=e2[i];a.suf2=e3[i];
   auto&w=z.de.word[i];a.punc=i<3||(w.size()&&ispunct((unsigned char)w[0]))||(w.size()>=2&&(unsigned char)w[0]==226);
   auto prop=[&](int k){return int(200*(u.leap[k]+40*(g.leap[k]+.2)/(g.count+1))/(u.count+40));};
   a.l1=prop(0);a.l2=prop(1);a.r1=prop(2);a.r2=prop(3);
  }
 }
 void fit(int nr,int trees){
  VV order;init(order);msg("computed permutations");
  for(int mode=0;mode<=2;mode++){
   vector<Row> samples;samples.reserve(8200000);long posCount=0,ct=0;
   mt19937 gen(1693+mode);VI cats;
   for(int s=0;s<(int)order.size();s++){
    const VI&ord=order[s];int n=ord.size();if(z.al[s].empty()||n>140)continue;
    Sent seq;seq.make(z.tx[s],attrs);
    auto rank=[&](int i){return i<0?-1:i==n?n:ord[i];};
    if(!s){Row row{};seq.features<true>(0,1,mode,row,&cats);}
    for(int i=mode==2?0:-1;i<n;i++){
     int lo=mode==1?max(0,i-RAD):i+1,hi=mode==0?i+1:min(mode==2?n-1:n,i+RAD);
     for(int j=lo;j<=hi;j++){
      if(mode==1&&(j==i+1||j==i))continue;
      bool y=mode==0?rank(j)!=rank(i)+1:mode==1?rank(j)==rank(i)+1:rank(j)<rank(i);
      ct++;if(!y&&mode&&gen()>neg[mode]*4294967295.)continue;
      samples.emplace_back();auto&r=samples.back();seq.features(i,j,mode,r);r.y=y;posCount+=y;
     }
    }
   }
   msg("train",mode,samples.size(),posCount,ct);
   model[mode].fit(samples,cats,78963+mode,trees,nr,mode?16:12);
  }
 }
 void write(VV const&data,string file){
  vector<vector<float>> scores(data.size());
  double total[3]{},cnt[3]{};
  #pragma omp parallel for schedule(dynamic,2) reduction(+:total,cnt)
  for(int s=0;s<(int)data.size();s++){
   Sent seq;seq.make(data[s],attrs);int n=seq.n;
   auto&out=scores[s];out.resize((n+1)*(n+1)*2);
   auto logodds=[&](int i,int j,int mode){
    if(abs(j-i)>RAD)return mode==1?-6.f:-3.8f;
    Row r;seq.features(i,j,mode,r);float p=model[mode].predict(r);
    float a=(.0003f+p)*neg[mode]/(1.0003f-p);
    total[mode]+=a/(1+a);cnt[mode]++;
    return logf(a);
   };
   for(int i=-1;i<n;i++)for(int j=0;j<=n;j++){
    auto*t=out.data()+((i+1)*(n+1)+j)*2;
    if(i+1==j)t[0]=logodds(i,j,0);
    else if(i!=j)t[0]=logodds(i,j,1);
    if(i>=0&&j<n&&j>i)t[1]=logodds(i,j,2);
   }
  }
  ofstream f(file,ios::binary);for(auto &v:scores)f.write((char*)v.data(),4*v.size());
  msg(file,"pred means%",total[0]*100/cnt[0],total[1]*100/cnt[1],total[2]*100/cnt[2]);
 }
};
int main(int argc,char**argv){
 Corpus z;z.load();Trainer tr(z);
 tr.fit(argc>1?atoi(argv[1]):900000,argc>2?atoi(argv[2]):16);
 tr.write(z.dev,"dev.ro");tr.write(z.test,"test.ro");
}
