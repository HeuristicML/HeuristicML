#include "base.h"
namespace sel {
struct Dsu {
 struct Part{int p,size; float lim;};
 vector<Part> u;
 Dsu(int n,float t):u(n){for(int i=0;i<n;i++)u[i]={i,1,t};}
 inline int find(int a){int b=u[a].p;if(b==a) return a; while(u[b].p!=b)b=u[b].p;u[a].p=b;return b;}
 inline void merge(int a,int b,float w,float t){if(u[a].size<u[b].size)swap(a,b); u[b].p=a;u[a].size+=u[b].size;u[a].lim=w+t/u[a].size;}
};
constexpr int CB=64,TB=48;
struct Region {
 Box b;
 float sz;
 float hist[CB+TB];
 void combine(const Region&q){b.add(q.b);sz+=q.sz;for(int i=0;i<CB+TB;i++)hist[i]+=q.hist[i];}
};
struct Proposal{Box b; float seg,sim,rank,frac,support;};
struct Props{
 Proposal *p;int n,m;
 unordered_map<uint64_t,int> keys;
 void put(const Region&r,int seg,int sim,float rank){
  Box b=r.b;if(min(b.w(),b.h())<10||max(b.w(),b.h())>6.2f*min(b.w(),b.h())||b.a()<350)return;
  uint64_t k=int(b.x)+int(b.y)*1024ull+int(b.X)*1048576ull+int(b.Y)*1073741824ull;
  if(n>=m) return;
  auto z=keys.emplace(k,n);
  if(z.second)p[n++]={b,float(seg),float(sim),rank,r.sz/b.a(),1};
  else {Proposal &u=p[z.first->second];u.frac=max(u.frac,r.sz/b.a());u.support++;u.rank=max(u.rank,rank);}
 }
};
struct Edge {int i,j;float v; bool operator<(const Edge &b)const{return v<b.v;}};
struct Search {
 int w,h,n;
 const byteu *rgb,*hsv,*lab;
 struct Pix{uint8_t a,b,c,t;};vector<Pix> pix;
 struct Pair{int x,y;};vector<Pair> edges,sorted;
 Search(int w,int h,const byteu*rgb,const byteu*hsv,const byteu*lab):w(w),h(h),n(w*h),rgb(rgb),hsv(hsv),lab(lab),pix(n){
  edges.reserve(n*4);
  for(int i=0;i<n;i++){
   int x=i%w,y=i/w;
   if(x)edges.push_back({i,i-1});
   if(y){edges.push_back({i,i-w}); if(x)edges.push_back({i,i-w-1});if(x+1<w)edges.push_back({i,i-w+1});}
   int dx=0,dy=0;
   if(x&&y&&x<w-1&&y<h-1){dx=lab[3*(i+1)]-lab[3*(i-1)];dy=lab[3*(i+w)]-lab[3*(i-w)];}
   int m=dx*dx+dy*dy;
   int o=(irnd((atan2f(dy,dx)+M_PI)*6.f/M_PI)%12);
   pix[i].t=(m<64?0:1+o+12*(m>=400)+12*(m>=2500));
  }
  sorted.resize(edges.size());
 }
 static float sim(const Region&a,const Region&b,float inv,int mode){
  Box c=a.b;c.add(b.b);
  float size=(a.sz+b.sz), col=0,tex=0;
  float na=1.f/a.sz,nb=1.f/b.sz;
  if(mode!=2){
   #pragma omp simd reduction(+:col)
   for(int i=0;i<CB;i++)col+=min(na*a.hist[i],nb*b.hist[i]);
   col*=.25f;
  }
  if(mode!=1){
   #pragma omp simd reduction(+:tex)
   for(int i=0;i<TB;i++)tex+=min(na*a.hist[i+CB],nb*b.hist[i+CB]);
   tex*=.5f;
  }
  float gap=c.a()-size;
  if(mode==3)return col+tex-.9f*c.a()*inv+.45f*size/c.a();
  if(mode==1)return col-2.f*gap*inv;
  return col+tex-(size+gap)*inv;
 }
 void go(int seg,const byteu*im,int mode,float k,int minSz,int ns,Props &props){
  int count[1025]={};
  vector<uint16_t> dist(edges.size());
  for(int i=0;i<(int)edges.size();i++){
    const byteu*a=im+3*edges[i].x;const byteu*b=im+3*edges[i].y;
    float d0=a[0]-b[0],d1=a[1]-b[1],d2=a[2]-b[2];
    if(mode==2){d1*=2;d2*=2;}
    if(mode==3){d1=0;d2=0;}
    if(mode==4){d0*=.18f;d1*=3;d2*=3;}
    int v=min(1023,irnd(sqrtf(sqr(d0)+sqr(d1)+sqr(d2))*2.f));
    count[v+1]++;dist[i]=v;
  }
  for(int i=1;i<1025;i++)count[i]+=count[i-1];
  for(int i=0;i<(int)edges.size();i++)sorted[count[dist[i]]++]=edges[i];
  Dsu ds(n,k);
  for(int l=0,i=0;l<1024;l++){
   float d=l*.5f;
   for(;i<count[l];i++){
    auto &e=sorted[i];int a=ds.find(e.x),b=ds.find(e.y);
    if(a!=b && d<=min(ds.u[a].lim,ds.u[b].lim))ds.merge(a,b,d,k);
   }
  }
  for(auto &e:sorted){int a=ds.find(e.x),b=ds.find(e.y);
    if(a!=b&&min(ds.u[a].size,ds.u[b].size)<minSz)ds.merge(a,b,0,0);
  }
  vector<int> ids(n,-1);int m=0;
  for(int i=0;i<n;i++)if(ds.u[i].p==i)ids[i]=m++;
  vector<Region> r(m);vector<vector<int>> adj(m);
  for(auto &a:r)a.b={float(w),float(h),0,0};
  for(int i=0;i<n;i++){
   int l=ids[i]=ids[ds.find(i)];int x=i%w,y=i/w;
   auto &a=r[l];a.b.add({float(x),float(y),x+1.f,y+1.f});a.sz++;
   float *p=a.hist;
   p[im[3*i]/16]+=1;p[16+im[3*i+1]/16]+=1;p[32+im[3*i+2]/16]+=1;p[48+hsv[3*i]/12]+=1;
   int t=pix[i].t; p[CB+t]+=1; p[CB+36+(t?1+((t-1)%6):0)]+=1;
   if(x&&ids[i-1]!=l){adj[l].push_back(ids[i-1]);adj[ids[i-1]].push_back(l);}
   if(y&&ids[i-w]!=l){adj[l].push_back(ids[i-w]);adj[ids[i-w]].push_back(l);}
  }
  for(int i=0;i<m;i++){
   auto&q=adj[i];sort(q.begin(),q.end());q.resize(unique(q.begin(),q.end())-q.begin());
   props.put(r[i],seg,-1,1.f/m);
  }
  for(int ime=0;ime<ns;ime++){
   int s=(ime==0?0:ime==1?3:ime==2?(seg&1?1:2):2);
   auto reg=r;reg.reserve(2*m);auto ad=adj;ad.reserve(m*2);
   priority_queue<Edge> pq; float inv=1.f/n;
   for(int i=0;i<m;i++)for(int j:ad[i])if(i<j)pq.push({i,j,sim(r[i],r[j],inv,s)});
   vector<int> used(2*m);int rem=m;
   while(!pq.empty()){
    auto [i,j,_]=pq.top();pq.pop();if(reg[i].sz==0||reg[j].sz==0)continue;
    int l=reg.size();reg.push_back(reg[i]);auto &a=reg.back();a.combine(reg[j]);
    reg[i].sz=reg[j].sz=0;ad.emplace_back();auto &q=ad.back();
    for(int t:{i,j})for(int k:ad[t]) if(reg[k].sz>0&&used[k]!=l){
      used[k]=l;q.push_back(k);ad[k].push_back(l);pq.push({l,k,sim(a,reg[k],inv,s)});
    }
    props.put(a,seg,s,1.f/--rem);
   }
  }
 }
};
extern "C" int ss(int w,int h,const byteu*rgb,const byteu*hsv,const byteu*lab,Proposal *p,int maxn,int mode){
 Props props{p,0,maxn,{}};Search S(w,h,rgb,hsv,lab);
 S.go(0,hsv,0,90,75,3,props);
 S.go(1,lab,2,70,65,3,props);
 S.go(2,rgb,0,175,130,2,props);
 S.go(3,lab,3,125,115,2,props);
 if(mode){S.go(4,hsv,0,240,180,2,props);S.go(5,lab,4,95,85,2,props);}
 return props.n;
}
}
