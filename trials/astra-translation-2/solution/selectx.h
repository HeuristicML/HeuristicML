#pragma once
// This header is included inside Choice. Conditional frequency evidence,
// excluding the observation's own fold while fitting the bagged trees.
struct Evidence {
 static constexpr int N=5;
 struct Histogram {
  int pos[N+1]={},n[N+1]={};
  void add(int f,int y){pos[0]+=y;pos[f]+=y;++n[0];++n[f];}
 };
 Dict<Histogram> hist;
 Histogram count;
 template<class F>void each(const VI&x,int a,F op){
  int n=x.size();auto id=[&](int i){return i<0?Bos:i>=n?Eos:x[i];};
  int l=id(a-1),ll=id(a-2),r=id(a+1),rr=id(a+2);auto&c=sx.c;
  op(0,ij(l,1));op(1,ij(r,2));op(2,ij(ll,3));op(3,ij(rr,4));
  op(4,ij(l,5+r*16));op(5,ij(c[l],6+c[r]*16));
  op(6,ij(ll,7+l*16));op(7,ij(rr,8+r*16));op(8,ij(c[ll],9+c[l]*16));op(9,ij(c[rr],10+c[r]*16));
  op(10,ij(c[l],11+r*16));op(11,ij(l,12+c[r]*16));
  for(int b=max(a-9,0);b<=min(a+9,n-1);b++)if(abs(b-a)>1)op(b<a?12:13,ij(x[b],b<a?13:14));
 }
 void build(const vector<Loc>&v,const VI&ids,int y){
  hist.alloc(min<size_t>(ids.size()*10+1,600000));
  for(int k:ids){auto[t,i,z]=v[k];int f=1+t%N;count.add(f,z==y);
   each(train[t].x,i,[&](int,u64 key){hist[key].add(f,z==y);});
  }
 }
 template<class Q>void fill(Q&q,const VI&x,int i,int f){
  auto get=[&](const int*a){return a[0]-(f?a[f]:0);};
  float prior=get(count.pos)/max(1.f,float(get(count.n)));
  float s[18]={};
  each(x,i,[&](int a,u64 key){auto*p=hist.get(key);if(!p)return;
   int n=get(p->n),z=get(p->pos);float d=(z-prior*n)/(n+6);
   if(a<12)s[a]=d;else{s[a]=max(s[a],d);s[a+2]=min(s[a+2],d);s[a+4]+=d;}
  });
  for(int j=0;j<18;j++)q[65+j]=clamp(int(128.5f+180*s[j]),0,255);
 }
};
