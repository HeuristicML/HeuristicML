#pragma once
#include "bin.h"
constexpr int LIMIT=128;
struct Filters {
 C v[LIMIT];int n=0;
 inline void add(C c){v[n++]=c;}
 void split(C c,float w=1){add(C(c.real()*w,0));add(C(0,c.imag()*w));}
 void compute(const BinModel&b,int t,int k,C a){
  auto &f=b.f[t];auto &g=b.m.frames[t];C x=g.X[k];float e=norm(x),hz=k*df;
  C y=cratio(f.Y[k],x);float m=f.M[k];
  float r=real(a),d=imag(a);
  // A bank of correction filters with varying dependence on frequency,
  // signal level, uncertainty etc.
  float v[]={1.f,hz/2200.f,hz<230?.75f:0.f,hz>1300?.5f:.0f,sqrtf(e)*3,clip(loga(e+.00001f)/6,-2,0),
   abs(m)-.8f,abs(r)-.8f,abs(r-m),abs(d),clip(abs(imag(y))),clip(sqrtf(g.power),0,2),b.ev-.75f,
   b.notes.harm[t].s[0].p*b.notes.harm[t].s[1].p-.5f};
  for(float h:v){add(r*h);add(C(0,d*h));add(m*h);add(C(0,clip(imag(y),-1,1)*h));}
  add(m*m*m);add(r*r*r);add(m*r*r);add(d*d*m);add(C(0,d*r*r));add(C(0,d*m*m));add(f.mask);
  C u=cratio(f.b[k],x),sh=cratio(f.d[k],x);C l=cratio(f.a[k],x),s=cratio(f.c[k],x);
  auto ct=[](C a){return C(clip(a.real(),-1.5f,1.5f),clip(a.imag(),-1.5f,1.5f));};
  split(ct(u));split(ct(sh));split(ct(m*l));split(ct(m*s));
  split(ct(cratio(f.b[k],f.a[k])));split(ct(cratio(f.d[k],f.c[k])));
  auto &tf=b.tf.fit[t].part;C tf0=tf[0][k],tf1=tf[1][k];C p0=b.notes.harm[t].s[0].spec[k],p1=b.notes.harm[t].s[1].spec[k];
  auto&pred=b.prior.p[t];
  for(C v:{tf0-tf1,(tf0+tf1)*m,p0-p1,(p0+p1)*m,pred[0].local[k]-pred[1].local[k],pred[0].predictive[k]-pred[1].predictive[k],pred[0].vocal[k]-pred[1].vocal[k]}){
   C q=ct(cratio(v,x));split(q);add(q*(1.f-abs(r)));
  }
  assert(n<=LIMIT);
 }
};
// Estimate a linear combination of the synthesized waveforms by direct
// ridge regression on a split of the training set (see calfit.py). For
// inference we can equivalently sum the filters before the inverse FFT.
struct Calibration {
 using AY=vector<array<C,K>>;
 int size=0;float coeff[LIMIT]={};
 vector<float> apply(const BinModel&b,const AY&aa)const{
  auto&m=b.m;
  vector<float> y(m.x.size()),w(y.size());
  for(int t=0;t<m.T;t++){
   C out[K]={};for(int k=0;k<K;k+=2){
    Filters z;z.compute(b,t,k,aa[t][k]);float r=0,a=0;
    for(int j=0;j<size;j++){r+=z.v[j].real()*coeff[j];a+=z.v[j].imag()*coeff[j];}
    out[k]=m.frames[t].X[k]*C(1+r,a);
   }
   inverse(out,t,m.rms,y);
   for(int j=max(0,L/2-t*H);j<min(L,(int)y.size()+L/2-t*H);j++)w[t*H-L/2+j]+=sq(win[j]);
  }
  for(size_t j=0;j<y.size();j++)y[j]/=w[j];
  return y;
 }
 // Compute a waveform-domain Gram matrix from all synthesis filters.
 static vector<double> gram(const BinModel&b,const AY&aa){
  auto &m=b.m;
  Filters tmp;tmp.compute(b,0,0,0.f);int n=tmp.n;
  vector<vector<float>> design(n+1,vector<float>(m.x.size()));
  vector<float>w(m.x.size());vector<array<C,K>> z(n);
  for(int t=0;t<m.T;t++){
   for(int k=0;k<K;k+=2){
    Filters g;g.compute(b,t,k,aa[t][k]);C u=m.frames[t].X[k]*2.f;
    for(int j=0;j<n;j++)z[j][k]=u*g.v[j];
   }
   for(int j=0;j<n;j++){
    for(int k=1;k<K;k+=2)z[j][k]=0;
    inverse(z[j].data(),t,m.rms,design[j]);
   }
   for(int j=max(0,L/2-t*H);j<min(L,(int)w.size()+L/2-t*H);j++)w[t*H-L/2+j]+=sq(win[j]);
  }
  float sign=b.truth();double norm=0;
  for(size_t j=0;j<w.size();j++){
   design[n][j]=(m.s1[j]-m.s2[j])*sign;norm+=sq(design[n][j]);w[j]=1/w[j];
  }
  vector<double> mat((n+1)*(n+1));
  for(int j=0;j<=n;j++){
   if(j<n)for(size_t k=0;k<w.size();k++)design[j][k]*=w[k];
   for(int i=0;i<=j;i++){
    float dot=inner_product(design[j].begin(),design[j].end(),design[i].begin(),0.f);
    mat[j*(n+1)+i]=mat[i*(n+1)+j]=dot/(norm+1.e-10);
   }
  }
  return mat;
 }
};
