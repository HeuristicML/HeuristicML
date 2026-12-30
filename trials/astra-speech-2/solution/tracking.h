#pragma once
#include "harmonic.h"
// Complex least squares with a narrow positive definite band. Entries are
// lower triangular: a[i][d] = <column i, column i-d> incorporating priors.
template<int B> struct NormalEq {
 vector<array<C,B>> a;vector<C> b;
 NormalEq(int n):a(n),b(n){}
 void solve(){
  // banded Cholesky, inverse diagonal stored. Then triangular substitutions.
  int n=a.size();
  for(int i=0;i<n;i++){
   int d=min(B-1,n-1-i);
   float r=1.f/sqrtf(max(1.e-8f,real(a[i][0])));
   a[i][0]=r;b[i]*=r;
   for(int k=1;k<=d;k++){
    C v=(a[i+k][k]*=r);
    b[i+k]-=v*b[i];
    for(int j=1;j<=k;j++)a[i+k][k-j]-=v*conj(a[i+j][j]);
   }
  }
  for(int i=n-1;i>=0;i--){
   int d=min(B-1,n-1-i);for(int k=1;k<=d;k++)b[i]-=conj(a[i+k][k])*b[i+k];
   b[i]*=real(a[i][0]);
  }
 }
};
struct Filtered {
 C part[2][K]={};
};
struct TemporalFit {
 static constexpr int Q=12;
 vector<Filtered> fit;
 void setup(const vector<HarmPair>&H,float smooth=2.2f){
  int n=H.size();fit.resize(n);
  vector<array<int,2>> begin(n),count(n);int vars=0;
  for(int t=0;t<n;t++)for(int s:{0,1}){
   auto&p=H[t].s[s];begin[t][s]=vars;
   int c=min({Q,int(p.lines.size()),int(1700.f/p.hz)});
   count[t][s]=c;vars+=c;
  }
  NormalEq<2*Q+2> ne(vars);
  for(int t=0;t<n;t++)for(int s:{0,1}){
   auto &p=H[t].s[s];
   for(int j=0;j<count[t][s];j++){
    int i=begin[t][s]+j;auto&a=p.lines[j];
    ne.a[i][0]+=a.norm2+.064f+.32f*(1-p.p)/(.06f+p.p);ne.b[i]=a.dot;
    if(s==1)for(int k=0;k<count[t][0];k++){
     auto &b=H[t].s[0].lines[k];if(abs(b.hz-a.hz)>78)continue;
     C c=0;for(int r=max(a.lo,b.lo);r<=min(a.hi,b.hi);r++)c+=conj(a.v[r-a.lo])*b.v[r-b.lo];
     ne.a[i][i-(begin[t][0]+k)]+=c;
    }
    if(t>0&&j<count[t-1][s]){
     auto &prev=H[t-1].s[s];int k=begin[t-1][s]+j;
     float freq=.5f*(prev.hz+p.hz)*(1+j);
     float w=smooth*sqrtf(prev.p*p.p)*closeness((prev.g-p.g)/12)/(1+sq(freq/870));
     C z=polar(w,2*pi*freq*HOP()/sr);
     ne.a[i][0]+=w;ne.a[k][0]+=w;ne.a[i][i-k]-=z;
    }
   }
  }
  ne.solve();
  for(int t=0;t<n;t++)for(int s:{0,1}){
   auto &p=H[t].s[s];auto&r=fit[t].part[s];
   for(int j=0;j<count[t][s];j++){
    int i=begin[t][s]+j;auto&a=p.lines[j];
    C b=ne.b[i];for(int k=a.lo;k<=a.hi;k++)r[k]+=b*a.v[k-a.lo];
   }
  }
 }
 static constexpr int HOP(){return H;}
 void features(Feat&z,const Frame&f,int t,int k,float sign)const{
  auto&r=fit[t].part;
  C w=conj(f.X[k])/(norm(f.X[k])+1.e-12f);
  C a=w*r[sign<0][k],b=w*r[sign>0][k];
  z.add(real(a),-.28,1.48);z.add(real(b),-.28,1.48);z.sym(imag(a),.15);z.sym(imag(b),.15);
  z.add(real(a-b),-1.6,1.6);z.sym(imag(a-b),.18);
  z.add((mag(a)-mag(b))/(mag(a)+mag(b)+.03f),-1,1);
  z.pos(mag(1.f-a-b),.2);
 }
};
