#pragma once
// This header is included within Orders.
// Additional cross-fit ordering evidence. Condition local displacement
// histograms on word and class windows, with backed off word statistics.
struct ContextStats {
 static constexpr int d=6;
 struct Stat {
  int n=0;
  int count[d]={};
  void observe(int *a){n++;for(int i=0;i<d;i++)count[i]+=a[i];}
 };
 using Block=array<Stat,Folds+1>;
 using Info=array<Val,d*2>;
 Dict<int>ptr;
 vector<Block> blocks;
 using Keys=array<u64,7>;
 bool enabled=false;
 Keys keys(int a,int b,int c)const{
  int p=sx.c[a],q=sx.c[b],r=sx.c[c];
  return {ij(1+b,p),ij(1+b,256+r),ij(1+b,512+p*256+r),ij(1+b,70000+a),ij(1+b,500000+c),ij(0,1+(p*256+q)*256+r),ij(0,20000000+q)};
 }
 Keys at(const VI&x,int i)const{return keys(i?x[i-1]:Bos,x[i],i+1<x.size()?x[i+1]:Eos);}
 void build(int end){
  enabled=true;ptr.alloc(3500000);
  // retain repeated contexts, which can be present on a held-out fold
  for(int t=0;t<end;t++){
   auto&x=train[t].x;
   for(int i=0;i<x.size();i++)for(auto key:at(x,i))++ptr[key];
  }
  int k=0;for(auto&it:ptr.tab)if(it.k)it.v=it.v>=3?++k:0;blocks.resize(k+1);
  Proj pr;
  for(int t=0;t<end;t++){
   auto&p=train[t];auto&x=p.x;pr.set(p);int fold=1+t%Folds;
   int n=x.size();
   for(int i=0;i<n;i++){
    int a[d]={};
    if(pr.r[i]>=0){
     for(int j=max(0,i-6);j<=min(n-1,i+6);j++){
      int v=pr.label(min(i,j),max(i,j));if(v==1)a[2*(abs(j-i)>1)+(j>i)]++;
     }
     a[4]=1;
    }
    if(i+1<n){int v=pr.label(i,i+1);a[5]=v>=0&&pr.r[i]+1==pr.l[i+1];}
    for(auto key:at(x,i)){
     int h=ptr.at(key);if(h){blocks[h][0].observe(a);blocks[h][fold].observe(a);}
    }
   }
  }
  fprintf(stderr,"[%.2f] local histories %d\n",now(),k);
 }
 void estimate(Info&y,const VI&x,int i,int fold)const{
  Keys u=at(x,i);float c[2*d]={},z[2]={};Stat e;
  for(int j=0;j<u.size();j++){
   auto&v=blocks[ptr.at(u[j])];auto&t=v[0];const Stat&b=fold?v[fold]:e;
   int n=t.n-b.n;if(!n)continue;
   int type=(j<5);float w=j==6?.28f:j==2?2.f:j>=3?1.35f:1.f;
   w/=n+(j==6?1.f:12.f);z[type]+=n*w;
   for(int k=0;k<d;k++)c[type*d+k]+=w*(t.count[k]-b.count[k]);
  }
  for(int k=0;k<d;k++){
   float f=c[k]/max(.01f,z[0]);
   float h=(c[d+k]+.45f*f)/(.45f+z[1]);
   y[k]=min(255,int(159*sqrtf(f)));y[d+k]=min(255,int(159*sqrtf(h)));
  }
 }
};
ContextStats extended;
constexpr int Q=P+40;
using Qrow=Bag::Row<Q>;
struct FullContext:Context {
 vector<ContextStats::Info>info;
 void setup(const VI&x,const vector<WStat>&w,int f){
  prepare(x,w);if(!extended.enabled)return;
  info.assign(x.size()+2,{});for(int i=0;i<x.size();i++)extended.estimate(info[i+1],x,i,f);
 }
 void full(Qrow&q,int a,int b)const{
  Row r;make(r,a,b);copy(r.begin(),r.end(),q.begin());int j=P;
  if(!extended.enabled)return;
  for(int u:{a+1,b+1}){
   for(auto v:info[u])q[j++]=v;
   q[j++]=info[u-1][11];q[j++]=info[u+1][11];q[j++]=info[u-1][9];q[j++]=info[u+1][8];
  }
  int m=255,n=255,up=0,down=0,un=0;
  for(int t=a+1;t<=b;t++){
   auto&v=info[t];m=min(m,(int)v[11]);n=min(n,(int)v[10]);
   up=max<int>(up,v[8]);down=max<int>(down,v[9]);un+=v[10]<119;
  }
  q[j++]=m;q[j++]=n;q[j++]=up;q[j++]=down;q[j++]=un;
  q[j++]=info[a+1][8];q[j++]=info[b+1][9];q[j++]=min(255,(int)info[a+1][9]+info[b+1][8]);
 }
 static array<bool,Q> cats(){array<bool,Q>q={};auto r=nominal();copy(r.begin(),r.end(),q.begin());return q;}
};
