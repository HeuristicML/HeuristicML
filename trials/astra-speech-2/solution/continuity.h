#pragma once

constexpr int RR=16;
struct Continuity {
 int n;
 vector<array<float,RR+1>> path,closeness;
 float rel(int i,int j)const{return i<j?closeness[i][j-i]:closeness[j][i-j];}
 template<class T> void features(Feat&z,const T&o,const Local&l,int i,int j)const{
  const auto&a=o.vv[i];const auto&b=o.vv[j];float dt=j-i;
  auto r=j-i<=R?o.near.data[i][R+j-i]:Rel();
  z.pos(dt,5);z.add(r.rel,-1,1);z.add(r.cos,-1,1);z.add(r.conf);z.add(r.c1,-1,1);z.add(r.c2,-1,1);z.add(r.dot,-1,1);z.pos(r.ov,2);
  z.add(path[i][j-i],-1,1);
  float sign=1,w=0,pr=1,lo=10,low=10,pa=1,drift=0,cons=0,gap=0;
  for(int t=i;t<j;t++){
   auto&r=o.near.data[t][R+1];float d=r.rel;
   sign*=d<0?-1:1;
   lo=min(lo,abs(d));w+=abs(d);pr*=d;pa=min(pa,r.conf);
   auto&p=o.vv[t];auto&q=o.vv[t+1];low=min(low,min(p.v.amplitude,q.v.amplitude));
   drift+=abs(p.v.g-q.v.g);gap=max(gap,abs(p.v.g-q.v.g));
   cons+=p.v.quality;
  }
  z.add(sign);z.add(lo);z.add(w/dt);z.add(pr,-1,1);z.add(pa);z.pos(low,.25);z.pos(drift,22);z.add(cons/dt);z.pos(gap,18);
  float m=0,hi=0,weight=0;
  for(int k=i+1;k<j;k++){
   float d=path[i][k-i]*path[k][j-k];m+=d;weight+=fabs(d);if(abs(d)>abs(hi))hi=d;
  }
  z.add(m/dt,-1,1);z.add(m/(weight+.01f),-1,1);z.add(hi,-1,1);
  auto &u=a.v;auto &v=b.v;
  z.pos(u.amplitude,.6);z.pos(v.amplitude,.6);z.pos(a.w.amplitude,.3);z.pos(b.w.amplitude,.3);
  z.add(u.quality);z.add(v.quality);z.add(a.w.quality);z.add(b.w.quality);z.add(a.clarity);z.add(b.clarity);
  z.pos(u.weight,2);z.pos(v.weight,2);z.pos(a.w.weight,.6);z.pos(b.w.weight,.6);
  z.pos(abs(u.g-v.g),10);z.pos(abs(u.g-v.g),35);z.pos(abs(a.w.g-v.g),15);z.pos(abs(b.w.g-u.g),15);z.pos(abs(a.w.g-b.w.g),15);
  z.pos(abs(u.g+.5f*dt*(u.velocity+v.velocity)-v.g),8);
  z.pos(abs(u.velocity-v.velocity),3);z.pos(fabs(a.w.g-u.g),20);z.pos(fabs(b.w.g-v.g),20);
  z.sym((a.w.g-u.g)*(b.w.g-v.g),900);
  z.pos(abs(u.g-v.g)/(2+dt),2);
  auto p=l.anchor[i];auto q=l.anchor[j];
  float f1=p?p->f:0,f2=q?q->f:0;
  z.pos(abs(f1-f2),32);z.add(p?p->prob:0);z.add(q?q->prob:0);
  z.pos(abs(u.spec[0]-v.spec[0]),2);
  float e=0,h=0;
  for(int k=0;k<16;k++){e+=sq(u.harm[k]-v.harm[k]);h+=sq(u.spec[k]-v.spec[k]);}
  z.pos(e,70);z.pos(h,70);
  C c=u.h[0]*conj(v.h[0]),d=u.h[1]*conj(v.h[1]);z.sym(real(c*c*conj(d)),.13);
  for(auto&sp:o.sp){
   auto&x=sp.a[i];auto&y=sp.a[j];float d=inner(x.x,y.x);
   z.add(d/(x.raw*y.raw+.001f),-1,1);z.pos(sq(x.raw)+sq(y.raw)-2*d,2);z.sym(d,.5);
  }
 }
 template<class T> void init(const T&o,const Local&l,const RF&rf,Data*d=nullptr,RNG*rng=nullptr,int limit=5000){
  n=o.vv.size();path.resize(n);closeness.resize(n);
  for(int i=0;i<n;i++){
   path[i][0]=1;closeness[i][0]=1;
   for(int j=i+1;j<=min(n-1,i+RR);j++){
    float a=0,b=0;
    for(int k=max(i,j-R);k<j;k++){
     float r=o.near.rel(k,j);float wt=abs(r)*(7-abs(k-j));
     a+=wt*r*path[i][k-i];b+=wt;
    }
    float c=min(j-i,R)*.16f;
    path[i][j-i]=j-i>R?a/(b+.001f):(1-c)*o.near.rel(i,j)+c*a/(b+.001f);
   }
  }
  for(int i=0;i<n;i++)if(l.anchor[i])for(int j=i+1;j<=min(n-1,i+RR);j++)if(l.anchor[j]){
   if(d&&rng&&uni(*rng)>float(limit)/(RR*n))continue;
   Feat z;features(z,o,l,i,j);
   if(d)d->add(z,l.anchor[i]->target*l.anchor[j]->target>0?1:-1);
   else closeness[i][j-i]=rf.pred(z);
  }
 }
};
// A different view of the separation from utterance-specific two-component
// density estimation on the acoustic discriminant factors.
struct Separation {
 struct Row {
  Vec y={};float len=0,pca=0,em=0,loud=0;
 };
 vector<Row> row;
 float var=0,contrast=0,shift2=0,proj=0;
 void init(const Space&sp,const Continuity&co,const Local&l,float center,float normp,float lenp,float decay){
  int n=sp.a.size();row.resize(n);
  vector<Vec>x(n);vector<float>w(n);float den=0,sw=0;Vec mean={};
  for(int i=0;i<n;i++){
   auto p=l.anchor[i];x[i]=sp.a[i].x;float t=p?p->amp:0;
   float z=powf(min(.36f,max(t-.025f,.002f)),center);shift(mean,x[i],z);den+=z;
   w[i]=powf(min(.85f,max(t-.025f,.002f)),.5f);sw+=w[i];
  }
  for(auto&u:mean)u/=max(.00001f,den);
  for(auto&v:x){shift(v,mean,-1);float h=powf(2.f/(.5f+length(v)),normp);for(auto&u:v)u*=h;}
  Vec cov[FACT]={};float ev=0,tr=0;
  for(int i=0;i<n;i++){
   auto&r=row[i];float d=.01f;
   for(int j=max(0,i-RR);j<=min(n-1,i+RR);j++){
    float c=co.rel(i,j);
    float u=(sp.a[j].w+.035f)*c*abs(c)/(1.f+decay*sq(i-j));
    d+=fabs(u);shift(r.y,x[j],u);
   }
   for(auto&u:r.y)u/=d;
   r.len=length(r.y);float sc=powf(1.3f/(.3f+r.len),lenp);r.len*=sc;
   for(auto&u:r.y)u*=sc;
   for(int k=0;k<FACT;k++)shift(cov[k],r.y,r.y[k]*w[i]);
  }
  Vec dir;dir.fill(.1f);for(int it=0;it<18;it++){
   Vec z;for(int j=0;j<FACT;j++)z[j]=inner(cov[j],dir);
   ev=length(z);for(int j=0;j<FACT;j++)dir[j]=z[j]/ev;
  }
  for(int i=0;i<FACT;i++)tr+=cov[i][i];
  var=ev/(sw+.001f);contrast=ev/(tr+.0001f);
  // EM for two normal densities, fixed priors and spherical variance.
  Vec m1=dir,m2=dir;for(auto&v:m2)v*=-1;
  for(int it=0;it<7;it++){
   Vec n1={},n2={};float s1=0,s2=0;
   for(int i=0;i<n;i++){
    auto &r=row[i];
    float s=inner(r.y,m1)-inner(r.y,m2)-.5f*(inner(m1,m1)-inner(m2,m2));r.em=s*.5f;
    float p=1/(1+expf(clip(-5.f*s,-45,45)));
    s1+=w[i]*p;s2+=w[i]*(1-p);shift(n1,r.y,w[i]*p);shift(n2,r.y,w[i]*(1-p));
   }
   for(int k=0;k<FACT;k++){m1[k]=n1[k]/max(s1,1.e-7f);m2[k]=n2[k]/max(s2,1.e-7f);}
  }
  shift(m1,m2,-1);shift2=length(m1);proj=abs(inner(dir,m1))/shift2;
  for(auto &r:row)r.pca=inner(dir,r.y);
 }
 void features(Feat&z,int i,int j)const{
  auto &x=row[i],&y=row[j];float b=inner(x.y,y.y);
  z.sym(b,.4);z.add(b/(x.len*y.len+.001f),-1,1);z.pos(sq(x.len)+sq(y.len)-2*b,1.5);
  z.sym(x.pca*y.pca,.3);z.sym(x.em*y.em,.3);z.add(contrast);z.pos(var,.7);z.add(proj);z.pos(shift2,1.4f);
  z.pos(x.len,1);z.pos(y.len,1);
 }
};
