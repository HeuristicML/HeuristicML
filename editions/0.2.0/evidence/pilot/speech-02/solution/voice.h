#pragma once
#include "links.h"
inline float sgn(float v){return v>=0?1:-1;}
// Improve temporal links by pooling evidence on triangles
struct Neighbors {
 static const int D=2*J;
 using Vec=array<float,D*2+1>;
 vector<Vec> v;int T;
 Neighbors(const Links&l,const Clip&a,bool ev=false):v(l.T),T(l.T){
  for(int t=0;t<T;t++){
   v[t][D]=1;
   for(int d=1;d<=D&&d+t<T;d++){
    int u=t+d;
    float sum=0,wt=0,ac=0,hi=0,lo=0;
    for(int k=max(u-J,0);k<=min(T-1,t+J);k++)if(k!=t&&k!=u){
     float x=l.get(t,k)*l.get(k,u);
     float w=sq(x)+.14f*abs(x);
     sum+=x*w;wt+=w;ac+=abs(x);hi=max(hi,x);lo=min(lo,x);
    }
    float p=l.get(t,u),q=sum/(wt+.09f);
    float m=d<=J?.60f*p+.68f*q:.91f*q;
    float c=clip(m,-.995f,.995f);
    v[t][D+d]=v[u][D-d]=c;
    
   }
  }
 }
 float operator()(int t,int u)const{return abs(t-u)>D?0:v[t][D+u-t];}
};
// Voice descriptors. r: local spectral shape. h: harmonic source and phase.
const int B1=24,B2=32,SR=B1*2+B2*2,SH=60,SX=20,S0=SR+SH+SX,S1=S0+80,S2=S1+60,SV=S2+73;
struct HTable{
 float tab[19][19][37]={};
 HTable(){for(int r=5;r<=18;r++) for(int i=1;i<=r;i++)for(int j=-r;j<=r;j++)if((i-j)&1){
  float x=(pi/(2*r+2))*(i-j);tab[r][i][18+j]=cosf(x)/sinf(x);
 }}
} table;
struct Voice{
 float v[SV]={};
 void add(const Voice&b,float w){for(int i=0;i<SV;i++)v[i]+=w*b.v[i];}
 void scale(float x){for(float &f:v)f*=x;}
 void spectrum(const Spec&s,const Mask&r,const Frame&b){
  float f0=b.a[0].f,conf=b.a[0].p;
  float h1[B1]={},h2[B2]={};
  float pw=1.e-9f,peak=0,cnt=0,ss=0,cc=0,high=0,med=0,tilt=0,m1=0,m2=0,cent=0,sd=0,br=0,br2=0;
  const int M=24; Z z[M+1]={};float hp[M+1]={},ha[M+1]={},ma[M+1]={};
  for(int k=0;k<s.n;k++){
   auto &p=s.pk[k];float f=p.f;
   float u=.5f*(1+r.m[k]);float e=p.p*sq(u);float a=sqrtf(e);
   float x=bark(f)*(B1-1.002f)/(NB-1.001f),y=f*((B2-1.001f)/4000);
   int i=x,j=y;h1[i]+=e*(i+1-x);h1[i+1]+=e*(x-i);h2[j]+=e*(j+1-y);h2[j+1]+=e*(y-j);
   pw+=e;peak=max(peak,e);cnt+=a;float mt=match(f,f0); ss+=e*mt;cc+=a*mt;
   high+=e*(f>=1900);med+=e*(f>=920);tilt+=a*logf(f+70);
   m1+=p.wid*e;m2+=p.wid*a;cent+=e*f;sd+=e*f*f;
   br+=p.qual*e;br2+=p.qual*a;
   int h=harm(f,f0);
   if(h<=M){
    float m=hit(.8f*hd(f,f0));
    if(a*m>ha[h]){hp[h]=e;ha[h]=a*m;ma[h]=m;z[h]=p.ph;}
   }
  }
  float *p=v;
  for(int b=0;b<2;b++){
   int n=b?B2:B1;float *h=b?h2:h1;
   float sum=0;
   for(int i=0;i<n;i++){
    float d=h[i],l=i?h[i-1]:0,r=i<n-1?h[i+1]:0;
    p[i]=logf((d+.43f*(l+r))/pw+.00018f);
    p[n+i]=sqrtf(d/pw+.00001f);
    sum+=p[i];
   }
   for(int i=0;i<n;i++)p[i]-=sum/n;
   p+=n*2;
  }
  assert(p==v+SR);
  // normalized harmonic energies, polarity and relative phases
  float u=1/sqrtf(pw);Z prev=1;
  for(int h=1;h<=8;h++)*p++=sqrtf(ha[h]*u);
  for(int h=2;h<=8;h++){
   Z phase=z[h]*conj(z[h-1]*z[1]);float w=sqrtf(sqrtf(ha[h]*ha[h-1]/pw))*sqrtf(ha[1]*u);
   *p++=real(phase)*w;*p++=imag(phase)*w;
  }
  for(int h=2;h<=8;h++){
   Z phase=z[h+1]*z[h-1]*conj(z[h]*z[h]);float w=sqrtf(sqrtf(ha[h+1]*ha[h-1]/pw))*sqrtf(ha[h]*u);
   *p++=real(phase)*w;*p++=imag(phase)*w;
  }
  for(int typ=0;typ<4;typ++){
   Z sm=0;float sw=1.e-7f;
   for(int i=1;i<=16;i++)for(int j=i;j+i<=M;j++){
    if(typ==0&&i!=1||typ==1&&i!=2||typ==3&&i==1)continue;
    float w=ha[i]*ha[j]*ha[i+j]/(pw*sqrtf(pw));if(typ==3)w=sqrtf(w);
    sm+=w*z[i]*z[j]*conj(z[i+j]);sw+=w;
   }
   sm/=sw+(typ==3?.05f:.008f);
   *p++=sm.real();*p++=sm.imag();*p++=abs(sm);
  }
  // 48 elapsed. OQ proxies, first-harmonic relative strengths
  float odd=0,even=0,rms=0;
  for(int h=1;h<=M;h++){
   if(h<=6)*p++=logf((ha[1]+.007f/u)/(ha[h+1]+.007f/u));
   if(h&1)odd+=ha[h];else even+=ha[h];rms+=sq(ha[h]);
  }
  *p++=odd*u; *p++=even*u; *p++=(odd-even)/(odd+even+.001f); *p++=rms/pw;
  *p++=pos(ha[1]-ha[2])*u;*p++=ha[1]/(ha[1]+ha[2]+ha[3]+.01f/u);
  assert(p==v+SR+SH);
  *p++=peak/pw;*p++=cnt*u;*p++=ss/pw;*p++=cc/(cnt+.00001f);
  *p++=logf(.00001f+high/pw);*p++=logf(.00001f+med/pw);*p++=tilt/(cnt+.00001f);
  *p++=cent/pw;*p++=sqrtf(pos(sd/pw-sq(cent/pw)));
  *p++=m1/pw;*p++=m2/(cnt+.00001f);*p++=br/pw;*p++=br2/(cnt+.00001f);
  *p++=b.P;*p++=b.Pr;*p++=conf;*p++=clip(db(pw),-30,18);
  *p++=logf(f0/160)*conf; *p++=abs(logf(f0/160))*conf;*p++=logf(f0/160)*clip(.25f+(.07f*db(pw)));
  assert(p==v+S0);
 }
 // Channel coloration independent of exact harmonic numbering, pulse structure
 // after approximate minimum-phase equalization, and local aperiodicity.
 void extra(const Spec&s,const Mask&mask,const array<Motion,K>&tr,float pitch){
  float *o=v+S0;
  const int L=80;
  float env[L]={};float total=1.e-9;
  struct Zone{float p=0,a=0,w=0,m=0,no=0,hm=0,mx=0,stable=0,near=0,dop=0,dr=0,cc=0,pmin=0;};
  Zone z[5];
  const int R=18;
  Z h[R+1]={};float g[R+1]={};
  for(int i=0;i<s.n;i++){
   const auto&b=s.pk[i];auto &m=tr[i];float f=b.f;
   float u=.5f*(1+mask.m[i]),p=b.p*sq(u),a=sqrtf(p);
   total+=p;float band=f*((L-1.001f)/4000);int l=int(band);
   env[l]+=p*(l+1-band);env[l+1]+=p*(band-l);
   float th=hit(.75f*hd(f,pitch));
   int j=harm(f,pitch);
   if(j<=R&&a*th>g[j])g[j]=a*th,h[j]=b.ph;
   auto &r=z[f<450?0:f<950?1:f<1700?2:f<2750?3:4];
   r.p+=p;r.a+=a;r.w+=a*b.wid;r.m+=a*abs(b.skew);r.no+=a*(1-th);r.hm+=p*th;r.mx=max(r.mx,p);
   auto &y=m.span[::R-1],&x=m.span[::R+1];
   r.near+=a*min(x.conf,y.conf);r.stable+=a*min(x.conf,y.conf)*min(m.span[::R+2].conf,m.span[::R-2].conf);
   r.dop+=a*clip(abs(x.df+y.df),0,70);r.dr+=a*abs(x.gain+y.gain);
   r.cc+=a*abs(m.fm);
  }
  for(int i=0;i<L;i++)*o++=logf((env[i]+.26f*((i?env[i-1]:0)+(i<L-1?env[i+1]:0)))/total+.00004f);
  assert(o==v+S1);
  for(auto&r:z){float d=1/(r.a+.012f*sqrtf(total)),w=1/(r.p+.0001f*total);
   *o++=logf(r.p/total+.00001f);*o++=r.a*sqrtf(w);*o++=r.w*d;*o++=r.m*d;
   *o++=r.no*d;*o++=r.hm*w;*o++=r.mx*w;*o++=r.near*d;
   *o++=r.stable*d;*o++=r.dop*d;*o++=r.dr*d;*o++=r.cc*d;
  }
  assert(o==v+S2);
  int r=min(R,max(5,int(3980/pitch)));
  float amp[R+1]={},mag[R+1]={};Z coeff[R+1]={};
  for(int k=1;k<=r;k++){
   amp[k]=g[k]/sqrtf(total);
   mag[k]=logf(.009f+amp[k]+.12f*((k>1?g[k-1]:0)+(k<r?g[k+1]:0))/sqrtf(total));
  }
  // Discrete Hilbert transform of log-amplitudes on an even grid indexed by harmonics.
  float d=pi/(2*r+2);mag[0]=mag[1];
  for(int i=1;i<=r;i++){
   float phi=0;
   for(int j=-r;j<=r;j++)if((i-j)&1){
    phi-=(mag[abs(j)]-mag[r])*table.tab[r][i][18+j];
   }
   coeff[i]=cis(phi/(r+1))*h[i];
  }
  for(int j=0;j<=1;j++){
   Z *y=j?h:coeff;
   for(int k=1;k<=7;k++){
    Z t=0;float den=.035f;
    for(int i=1;i+k<=r;i++){
     float p=sqrtf(amp[i]*amp[i+k]);
     t+=p*y[i+k]*conj(y[i]);den+=p;
    }
    t/=den;Z v=t*conj(y[k])*sqrtf(amp[k]);
    *o++=v.real();*o++=v.imag();*o++=abs(t);
   }
  }
  Z a=0;float n=.01f;
  for(int i=1;i<r;i++){
   float w=sqrtf(amp[i+1]*amp[i]);a+=w*coeff[i+1]*conj(coeff[i]);n+=w;
  }
  *o++=abs(a)/n;
  Z step=conj(unit(a)),step1=step;
  for(int i=1;i<=10;i++){
   Z y=coeff[i]*step1*sqrtf(amp[i]);*o++=y.real();*o++=y.imag();step1*=step;
  }
  for(int i=2;i<=6;i++){
   Z y=coeff[i]*conj(coeff[i-1]*coeff[1])*sqrtf(amp[i]*amp[i-1]);*o++=y.real();*o++=y.imag();
  }
  assert(o==v+SV);
 }

};
struct PitchSet{
 int n=0;struct Elem{float f,w,t;};Elem z[640];
 float tot=0;
 void frame(const Sal&s,const Frame&b,int j,float weight,float dt){
  auto &a=b.a[j];
  if(weight<.00001f)return;
  tot+=weight;
  for(int k=0;k<s.nc;k++){
   float c=a.cand[k];if(c<.04f)continue;
   float w=weight*sq(c)/(.12f+a.p);
   if(n<640)z[n++]={logf(s.c[k].f/160),w,dt};
  }
 }
};
struct FP {
 float f=0,w=0,conf=0,dev=0,sl=0,alt=0,pa=0,tm=0,mx=0;
 void get(const PitchSet&p){
  float best=0,lo=0;float score[640];
  for(int i=0;i<p.n;i++){
   float s=0;for(int j=0;j<p.n;j++)s+=p.z[j].w*hit((p.z[j].f-p.z[i].f)*9);
   if(s>best){best=s;f=p.z[i].f;}score[i]=s;
  }
  float tw=1.e-9f,sw=1.e-9f,s=0,s2=0,t=0,st=0,t2=1.e-6f;
  for(int i=0;i<p.n;i++){
   auto &z=p.z[i];float d=z.f-f;
   if(abs(d)>.16f&&score[i]>pa)alt=z.f,pa=score[i];
   float w=z.w*sq(hit(7*d));tw+=z.w;sw+=w;s+=d*w;s2+=sq(d)*w;t+=z.t*w;st+=z.t*d*w;t2+=sq(z.t)*w;
   mx=max(mx,z.w);
  }
  f+=s/sw;dev=sqrtf(pos(s2/sw-sq(s/sw)));sl=(st-s*t/sw)/(t2-t*t/sw+.7f*sw);tm=t/sw;
  w=best;conf=clip(best/(.025f+p.tot));pa/=tw;
 }
};
struct Key {
 int t=0;float label=0;
 float e=0,lev=0,wgt=0,conf=0,co=0,opp=0,pur=0,ov=0,maxe=0,dur=0;
 FP h[2];
 Voice v,oppv;
};
const int KR=14;
struct Scene {
 int T;
 vector<Key> k;
 float fmean=0,fsd=0,emean=0,esd=0;
 Voice center;
 int n()const{return k.size();}
 Scene()=default;
 Scene(const Clip&a,const Track &tr,const Frames&b,const Masks&y,const Neighbors&L,int stride=4,bool ev=false):T(a.T){
  vector<Voice> v(T); VF utility(T);
  for(int i=0;i<T;i++){
   auto&s=a.sp[i];auto&f=b[i];
   v[i].spectrum(s,y[i],f);v[i].extra(s,y[i],tr.pk[i],f.a[0].f);
   utility[i]=powf(s.E,.43f)*(.6f+.4f*f.P)*(.72f+.28f*f.a[0].p);
  }
  for(int start=0;start<T;start+=stride){
   int r=min(T,start+stride),t=start;
   for(int j=start+1;j<r;j++)if(utility[j]>utility[t])t=j;
   if(a.sp[t].E<.0005f&&n()>4)continue;
   k.emplace_back();auto &z=k.back();
   z.t=t;z.label=b[t].label;z.e=a.sp[t].E;z.conf=b[t].P;
   float wt=0,neg=0,sw=0,se=0,se2=0,dur=0,ov=0,pr=0,sconf=0;
   PitchSet p[2];
   for(int u=max(0,t-KR);u<=min(T-1,t+KR);u++){
    int d=u-t;float q=L(t,u),w=sq(q)*hit(d*.116f),s=w*clip(sqrtf(sqrtf(a.sp[u].E)),.23f,1.45f);
    auto&f=b[u];
    float c=s*(.65f+.35f*f.P);
    p[q<0].frame(a.sal[u],f,0,c,d);
    p[q>=0].frame(a.sal[u],f,1,c*clip(f.a[1].e/(.32f*f.S+.04f)),d);
    dur+=w; sconf+=abs(q)*s;
    if(q>0){
     se+=s*db(f.a[0].e);se2+=s*sq(db(f.a[0].e));wt+=s;z.maxe=max(z.maxe,f.a[0].e*sq(q));
     sw+=c;z.v.add(v[u],c);pr+=s*f.Pr;ov+=s*f.a[1].q;
    }else {neg+=s;z.oppv.add(v[u],s);}
   }
   z.oppv.scale(1/(neg+1.e-7f));z.v.scale(1/(sw+1.e-7f));z.lev=se/(wt+1.e-7f);z.maxe=db(z.maxe);
   z.opp=neg/(wt+neg);z.pur=pr/wt;z.ov=ov/wt;z.dur=dur;z.co=sconf/(wt+neg);
   for(int j=0;j<2;j++)z.h[j].get(p[j]);
   z.wgt=clip(sqrtf(sqrtf(z.e)),.075f,1.5f)*(.67f+.33f*z.co)*(.65f+z.h[0].conf*.65f);
   
  }
  float s=1.e-8f,e=1.e-8f;
  for(auto&z:k){
   float u=z.wgt,p=z.wgt*z.h[0].conf;s+=p;e+=u;
   fmean+=z.h[0].f*p;fsd+=sq(z.h[0].f)*p;emean+=z.lev*u;esd+=sq(z.lev)*u;center.add(z.v,u);
  }
  center.scale(1/e);fmean/=s;fsd=sqrtf(pos(fsd/s-sq(fmean)));emean/=e;esd=sqrtf(pos(esd/e-sq(emean)));
 }
};
// Bilinear speaker affinity models, from covariances of within-mixture descriptor contrasts.
struct Cov {
 double C[SV][SV]={},B[SV][SV]={},mean[SV]={};double num=0;
 void update(const Scene&s){
  float sw=0,sy=0;
  for(auto&z:s.k)sw+=z.wgt,sy+=z.wgt*z.label;
  double u=1/(sw+1.e-9),l=sy*u;
  if(abs(l)>.9)return;
  // uncentered second moment and signed cross moment between nonoverlapping patches
  double wt=0;Voice past;int st=0;float w=0;
  for(auto&z:s.k){
   while(st<s.n()&&s.k[st].t<z.t-26){auto &r=s.k[st++];w+=r.wgt;past.add(r.v,r.wgt*(r.label-l));past.add(s.center,-r.wgt*(r.label-l));}
   double cz=z.wgt*u,bz=cz*(z.label-l)*u*1.09;wt+=cz*w;
   for(int i=0;i<SV;i++){
    double c=z.v.v[i]*cz,d=(z.v.v[i]-s.center.v[i])*bz;mean[i]+=c;
    for(int j=0;j<SV;j++){C[i][j]+=c*z.v.v[j];B[i][j]+=d*past.v[j];}
   }
  }
  num++;
 }
 void add(const Cov&b){
  for(int i=0;i<SV;i++){mean[i]+=b.mean[i];for(int j=0;j<SV;j++)C[i][j]+=b.C[i][j],B[i][j]+=b.B[i][j];}num+=b.num;
 }
};
struct Metric {
 float A[SV][SV]={};
 void make(const Cov&c,int lo,int hi,float reg){
  int d=hi-lo;vector<vector<double>> C(d,vector<double>(d)),B=C,I=C,Y=C;
  for(int i=0;i<d;i++)for(int j=0;j<d;j++){
   int k=lo+i,l=lo+j;C[i][j]=c.C[k][l]/c.num-c.mean[k]*c.mean[l]/sq(c.num);
   B[i][j]=(c.B[k][l]+c.B[l][k])/c.num;
  }
  for(int i=0;i<d;i++)I[i][i]=1,C[i][i]=C[i][i]*(1+reg)+1.e-9;
  // small SPD inverse
  for(int k=0;k<d;k++){
   double f=1./C[k][k];for(int i=0;i<d;i++)I[k][i]*=f,C[k][i]*=f;
   for(int j=0;j<d;j++)if(j!=k){double u=C[j][k];for(int i=0;i<d;i++)I[j][i]-=u*I[k][i],C[j][i]-=u*C[k][i];}
  }
  for(int i=0;i<d;i++)for(int k=0;k<d;k++)for(int j=0;j<d;j++)Y[i][j]+=I[i][k]*B[k][j];
  for(int i=0;i<d;i++)for(int k=0;k<d;k++)for(int j=0;j<d;j++)A[i+lo][j+lo]+=Y[i][k]*I[k][j];
 }
 void map(Voice&u,const Voice&v)const{
  for(int j=0;j<SV;j++)u.v[j]=dot(A[j],v.v,SV);
 }
};
struct PLDA {
 Voice mu;Metric block,full;
 void fit(const Cov&c){
  for(int j=0;j<SV;j++)mu.v[j]=c.mean[j]/c.num;
  block.make(c,0,SR,.18f);block.make(c,SR,SR+SH,.25f);block.make(c,SR+SH,S0,.17f);
  block.make(c,S0,S1,.24f);block.make(c,S1,S2,.24f);block.make(c,S2,SV,.31f);
  full.make(c,0,SV,.48f);
 }
} model;
struct Proj {
 Voice centered,local,pr1,pr2,pr3,pr4,opp,pr5;
 void calc(const Scene&s,int i){
  centered=local=s.k[i].v;centered.add(model.mu,-1);local.add(s.center,-1);
  model.block.map(pr1,centered);model.full.map(pr2,centered);model.block.map(pr3,local);model.full.map(pr4,local);
  opp=s.k[i].oppv;opp.add(s.center,-1);opp.scale(clip(3.1f*s.k[i].opp));
  model.full.map(pr5,opp);
 }
};
