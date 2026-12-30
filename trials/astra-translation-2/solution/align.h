#pragma once
#include "common.h"
#include "classes.h"

// Bidirectional EM alignment.  A diagonal Model 2 initializes an HMM.
// Hidden state remembers the last conditioning position even on null emissions.
namespace Align {
struct Edge {int x,y; float prior;};
struct AP {unsigned short i,j; float p;};
struct Sent {vector<int> id; vector<AP> post[2];};
vector<Sent> data;
vector<Edge> edges;
Dict<float> priorlinks;
// Soft orthographic evidence based on a normalized edit alignment
float similar(const string&s,const string&t){
 int n=s.size(),m=t.size();
 if(min(n,m)<4||min(n,m)<max(n,m)*.55f||max(n,m)>70)return 0;
 int l=0;while(l<min(n,m)&&s[l]==t[l])l++;
 if(l>=4&&l>.67f*max(n,m))return .8f;
 if(!l&&s.back()!=t.back())return 0;
 int d[72];iota(d,d+m+1,0);
 for(int i=0;i<n;i++){
  int diag=d[0]++;
  for(int j=0;j<m;j++){
   int v=min({d[j]+1,d[j+1]+1,diag+(s[i]!=t[j])});diag=d[j+1];d[j+1]=v;
  }
 }
 float v=float(d[m])/max(n,m);return min(1.f,max(0.f,(.42f-v)*3.8f));
}
void init(bool refine){
 data.resize(train.size());Dict<int> map;map.alloc(10000000);
 edges.push_back({});
 for(int t=0;t<(int)train.size();t++){
  auto&p=train[t];int n=p.x.size(),m=p.y.size();
  VI&v=data[t].id; v.reserve((n+1)*(m+1));
  for(int j=-1;j<m;j++){
   int y=j<0?0:p.y[j];
   for(int i=-1;i<n;i++){
    int x=i<0?0:p.x[i];
    if(!x&&!y){v.push_back(0);continue;}
    int &id=map[ij(x,y)];
    if(!id){
     id=edges.size();
     float prior=(x&&y&&copy_id[x]==y)?1.f:0.f;
     edges.push_back({x,y,prior});
    }
    v.push_back(id);
   }
  }
 }
 if(refine){
  float cognate=cfg.F("cognate",.8),morph=cfg.F("mprior",.65);
  #pragma omp parallel for
  for(int i=1;i<(int)edges.size();i++){
   auto&g=edges[i];if(!g.x||!g.y||g.prior)continue;
   g.prior=cognate*similar(src.s[g.x],tgt.s[g.y])+morph*priorlinks.at(ij(g.x,g.y));
  }
 }
 fprintf(stderr,"[%.2f] lex pairs %zu\n",now(),edges.size());
}
constexpr int R=16;
struct Jump {
 float prob[2*R+1];
 float at(int d)const{return prob[max(-R,min(d,R))+R];}
 void start(){for(int d=-R;d<=R;d++)prob[d+R]=expf(-.75f*abs(d-1))+.04f;}
 void collect(const VF &p,int n){for(int i=0;i<n;i++)for(int j=0;j<n;j++)prob[max(-R,min(j-i,R))+R]+=p[i*n+j];}
 void norm(){float z=0; for(float&p:prob)z+=p;for(float&p:prob)p/=z;prob[0]*=.10f;prob[2*R]*=.10f;}
};
// Factorized class-conditional transition estimates. Each conditional
// histogram is shrunk towards the global expected jump histogram.
struct Cond {
 vector<Jump> prev,next;
 void reset(int k){prev.assign(k,{});next.assign(k,{});}
 void merge(const Cond&c){for(int i=0;i<(int)prev.size();i++)for(int j=0;j<=2*R;j++){
  prev[i].prob[j]+=c.prev[i].prob[j];next[i].prob[j]+=c.next[i].prob[j];}}
 void shrink(const Jump&global){
  for(auto*p:{&prev,&next})for(auto&c:*p){
   float z=0;for(float a:c.prob)z+=a;
   for(int j=0;j<=2*R;j++){
    float ref=global.prob[j]*(j==0||j==2*R?10.f:1.f)+1.e-10f;
    c.prob[j]=powf((c.prob[j]+120*ref)/((z+120)*ref),.77f);
   }
  }
 }
};
struct Work {
 VF e,fw,scale,b,c,trans,r,ec,counts;VI ids;Jump stat;VI cls;Cond cs;
 // Return the posterior in e (row major, with column n = unaligned)
 void diag(int n,int m,float p0,float tension){
  for(int j=0;j<m;j++){
   float*pj=e.data()+j*(n+1);
   float z=0,s=0,center=(j+.5f)/m;
   for(int i=0;i<n;i++){
    float d=expf(-tension*fabsf((i+.5f)/n-center));z+=d;pj[i]*=d;s+=pj[i];
   }
   s+=(pj[n]*=z*p0/(1-p0));s=1/s;
   for(int i=0;i<=n;i++)pj[i]*=s;
  }
 }
 void hmm(int n,int m,float p0,const Jump&jump,const Cond&cond){
  trans.resize(n*n);r.resize(n+1);fw.resize(m*n);scale.resize(m);b.resize(n);c.resize(n);
  for(int i=0;i<n;i++){
   float z=0;float*t=trans.data()+i*n;
   if(cond.prev.empty())for(int k=0;k<n;k++)z+=(t[k]=jump.at(k-i));
   else for(int k=0;k<n;k++){
    int id=clamp(k-i,-R,R)+R;float a=jump.prob[id];
    z+=(t[k]=a*cond.prev[cls[i]].prob[id]*cond.next[cls[k]].prob[id]);
   }
   z=(1-p0)/z;
   for(int k=0;k<n;k++)t[k]*=z;
  }
  for(int j=0;j<m;j++){
   float* a=fw.data()+j*n;const float*pj=e.data()+j*(n+1);
   float z=0;
   if(!j){
    for(int i=0;i<n;i++)z+=(a[i]=jump.at(i+1));
    z=1.f/z;
    for(int i=0;i<n;i++)a[i]*=z*((1-p0)*pj[i]+p0*pj[n]);
   }else{
    fill(a,a+n,0.f);
    for(int i=0;i<n;i++){
     const float *tr=trans.data()+i*n;
     float u=a[i-n];
     #pragma omp simd
     for(int k=0;k<n;k++)a[k]+=u*tr[k];
    }
    for(int i=0;i<n;i++)a[i]=a[i]*pj[i]+(pj[n]*p0)*a[i-n];
   }
   z=0;for(int i=0;i<n;i++)z+=a[i];
   scale[j]=1/z;
   for(int i=0;i<n;i++)a[i]*=scale[j];
  }
  // backward, starting with a soft final transition to the right boundary
  ec.assign(n*n,0.f);
  float z=0;
  for(int i=0;i<n;i++){b[i]=.1f+jump.at(n-i);z+=b[i]*fw[(m-1)*n+i];}
  for(int i=0;i<n;i++)b[i]/=z;
  for(int j=m-1;j>=0;j--){
   float*pj=e.data()+j*(n+1);
   float s=scale[j];float vs=pj[n]*p0;float np=0;
   if(j>0){
    float *prev=fw.data()+(j-1)*n;
    for(int k=0;k<n;k++){r[k]=b[k]*(s*pj[k]);pj[k]=0;}
    for(int i=0;i<n;i++){
     float null=b[i]*(vs*s);np+=null*prev[i];
     float u=prev[i];const float *t=trans.data()+i*n;
     float *acc=ec.data()+i*n;float out=0;
     #pragma omp simd reduction(+:out)
     for(int k=0;k<n;k++){
      float h=t[k]*r[k];out+=h;
      float post=u*h;acc[k]+=post;pj[k]+=post;
     }
     c[i]=out+null;
    }
    b.swap(c);
   }else{
    float sm=0;for(int i=0;i<n;i++){
     float p=b[i]*fw[i];float null=p*vs/(vs+(1-p0)*pj[i]);np+=null;pj[i]=p-null;sm+=pj[i];
     if(i+1<=R)stat.prob[R+i+1]+=pj[i];
    }
   }
   pj[n]=np;
  }
  stat.collect(ec,n);
  if(!cs.prev.empty())for(int i=0;i<n;i++)for(int j=0;j<n;j++){
   int d=clamp(j-i,-R,R)+R;
   cs.prev[cls[i]].prob[d]+=ec[i*n+j];cs.next[cls[j]].prob[d]+=ec[i*n+j];
  }
 }
};
// exp(digamma(z)), a fast approximation used in variational multinomial estimation
inline float edig(float z){float a=1.f;if(z<1){a=expf(-1.f/z);z+=1.f;} z-=.5f;return a*(z+.04166667f/(z+.08f));}
void direction(int dir,bool refine){
 auto&classes=dir?ty:sx;Cond cond;
 int nclass=refine&&cfg.I("cond",1)?classes.k:0;
 Jump jump;jump.start();int n1=cfg.I("ibm",4),n2=cfg.I("hmm",5);
 float p0=cfg.F("null",.16f),vb=cfg.F("vb",.05f),tens=cfg.F("tens",4);
 int K=edges.size();VF theta(K);
 for(int i=1;i<K;i++)theta[i]=1+edges[i].prior*50;
 int nth=omp_get_max_threads();vector<Work>ws(nth); for(auto&w:ws)w.counts.resize(K);
 auto&f=dir?tgt.f:src.f;
 VI card(f.size());for(int i=1;i<K;i++){auto g=edges[i];if((!dir&&!g.y)||(dir&&!g.x))continue;card[dir?g.y:g.x]++;}
 for(int it=0;it<=n1+n2;it++){
  bool last=it==n1+n2;
  #pragma omp parallel
  {
   auto&w=ws[omp_get_thread_num()];w.stat={};w.cs.reset(nclass);fill(w.counts.begin(),w.counts.end(),0.f);
   #pragma omp for schedule(static)
   for(int t=0;t<(int)data.size();t++){
    auto&d=data[t];auto&p=train[t];int n=p.x.size(),m=p.y.size();if(dir)swap(n,m);
    if(!n||!m)continue;
    int L=(n+1)*m;w.ids.resize(L);w.e.resize(L);
    for(int j=0;j<m;j++){
     for(int i=0;i<=n;i++){
      int col=i<n?i+1:0,id=d.id[dir?(col*(m+1)+j+1):((j+1)*(n+1)+col)];
      int idx=j*(n+1)+i;w.ids[idx]=id;w.e[idx]=theta[id];
     }
    }
    if(it<n1)w.diag(n,m,p0,tens);else{
     if(nclass){auto&seq=dir?p.y:p.x;w.cls.resize(n);for(int k=0;k<n;k++)w.cls[k]=classes.c[seq[k]];}
     w.hmm(n,m,p0,jump,cond);
    }
    if(last){auto &post=d.post[dir];post.reserve(m*2);
     for(int j=0;j<m;j++)for(int i=0;i<n;i++){
      float a=w.e[j*(n+1)+i];
      if(a>.06f)post.push_back({(unsigned short)(dir?j:i),(unsigned short)(dir?i:j),a});
     }
    }else for(int i=0;i<L;i++)w.counts[w.ids[i]]+=w.e[i];
   }
  }
  if(!last){
   if(it>=n1){jump={};for(auto&w:ws)for(int i=0;i<=2*R;i++)jump.prob[i]+=w.stat.prob[i];jump.norm();cond.reset(nclass);for(auto&w:ws)cond.merge(w.cs);cond.shrink(jump);}
   VF total(f.size(),1e-6f);float v=it==0?max(vb,.2f):vb;
   #pragma omp parallel for
   for(int k=1;k<K;k++){
    float t=edges[k].prior*2.f;for(auto&w:ws)t+=w.counts[k];theta[k]=t;
   }
   for(int k=1;k<K;k++)total[dir?edges[k].y:edges[k].x]+=theta[k];
   for(int i=0;i<(int)f.size();i++)total[i]=1.f/(edig(total[i]+v*card[i])+1e-8f);
   #pragma omp parallel for
   for(int k=1;k<K;k++){
    int x=dir?edges[k].y:edges[k].x;theta[k]=max(1.e-14f,edig(theta[k]+v)*total[x]);
   }
  }
  if(cfg.I("verbose"))fprintf(stderr,"[%.2f] %d iter%d\n",now(),dir,it);
 }
 fprintf(stderr,"[%.2f] Aligned dir %d, jump centered: ",now(),dir);for(int d=-3;d<=4;d++)fprintf(stderr,"%.3f ",jump.at(d));fprintf(stderr,"\n");
}
// Soft intersection followed by confidence-ordered grow and final passes.
void sym(bool second){
 float high=cfg.F("high",.75),grow=cfg.F("grow",.80f),final=cfg.F("final",.34f),one=cfg.F("one",1.25f);
 if(!second&&cfg.I("morph")){high=.75;grow=.80;final=.34;one=1.25;}
 long nx=0,ny=0,ux=0,uy=0,nl=0,nz=0;
 #pragma omp parallel for reduction(+:nx,ny,ux,uy,nl,nz)
 for(int t=0;t<(int)train.size();t++){
  auto&p=train[t];int n=p.x.size(),m=p.y.size(); if(!n||!m)continue;
  VI cx(n),cy(m),a(n*m);VF prod(n*m),sum(n*m);
  for(int k:{0,1})for(auto l:data[t].post[k]){
   int r=l.i*m+l.j;prod[r]=sum[r]*l.p;sum[r]+=l.p;
  }
  vector<pair<float,int>>v;auto put=[&](int r){int i=r/m,j=r%m;if(!a[r]){a[r]=1;cx[i]++;cy[j]++;p.a.emplace_back(i,j);}};
  for(int i=0;i<n*m;i++)if(sum[i]>0){
   if(sum[i]>=high&&prod[i]>=.095f)put(i);
   else if(sum[i]>.12f)v.emplace_back(sum[i],i);
  }
  sort(v.rbegin(),v.rend());
  bool more=true;while(more){more=false;
   for(auto [score,r]:v){if(score<grow)break; int i=r/m,j=r%m;
    if(a[r]||(cx[i]&&cy[j]))continue;
    for(int u=max(i-1,0);u<=min(i+1,n-1)&&!a[r];u++)for(int w=max(j-1,0);w<=min(j+1,m-1);w++)if(a[u*m+w]){put(r);more=true;break;}
   }
  }
  for(auto [s,r]:v){if(a[r]||s<final)continue;int i=r/m,j=r%m;if((!cx[i]&&!cy[j])||((!cx[i]||!cy[j])&&s>=one))put(r);}
  sort(p.a.begin(),p.a.end());
  nx+=n;ny+=m;nl+=p.a.size();ux+=count(cx.begin(),cx.end(),0);uy+=count(cy.begin(),cy.end(),0);nz+=p.a.empty();
 }
 fprintf(stderr,"[%.2f] Links %ld unaligned %.3f/%.3f no alignment %ld\n",now(),nl,double(ux)/nx,double(uy)/ny,nz);
}
void align(bool second){
 init(second);
 direction(0,second);
 direction(1,second);
 sym(second);
 data.clear();
 edges.clear();edges.shrink_to_fit();
 tick("word alignment finished");
}
}
