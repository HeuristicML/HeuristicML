#pragma once
#include "voice.h"
// Timbre and phase representation of a time slice, aligned to the foreground F0
struct FeatureMaker {
 static constexpr int nh=16;
 array<cx,K> rot;
 FeatureMaker(){for(int k=0;k<K;k++)rot[k]=polar(1.f,float(k*pi*L/N));}
 void features(const Wave&w,const Local&l,const Views&v,int t,Feat&space,Feat&ph,bool sec=false){
  auto &s=l.fr[t];auto &m=sec?v.v[t].b:v.v[t].a;float p=sec?s.q:s.p;
  ST y;ft.fft(w.x,t,y);
  float amps[nh+1]={},scores[nh+1]={};cx harmph[nh+1]={};
  float hi=0,vhi=0,lt=0,tot=0,centr=0,rich=0;
  for(auto &a:s.a){
   float f=a.f,r=.5f*((sec?-a.mask:a.mask)+1),A=sqrt(a.energy)*r;
   tot+=A;centr+=A*f;if(f>2200)hi+=A;if(f>3400)vhi+=A;if(f<600)lt+=A;
   int n=harm(f,p);
   float h=expkernel((f-p*n)/(12+.008f*f));
   rich+=A*h;
   if(n>nh)continue;
   float z=h*A;
   amps[n]+=z;
   if(z>scores[n]){
    int k=max(0,min(K-1,int(f/df+.5f)));cx q=y[k]*rot[k];
    scores[n]=z;
    float wt=cl(sqrt(A/(.018f*exp2f(m.le)+.002f)))*sqrt(h*r);
    harmph[n]=q*(wt/(abs(q)+1.e-9f));
   }
  }
  ph.n=0;space.n=0;
  ph.add(harmph[1].real()*0.f);
  for(int a=1;a<=5;a++)for(int b=a;b+a<=nh;b++){
   cx z=harmph[a]*harmph[b]*conj(harmph[a+b]);
   ph.add(z.real(),z.imag());
   if(a==1&&b<7){cx z2=z*z;ph.add(z2.real(),z2.imag());}
  }
  for(int a=2;a<nh;a++){
   cx z=harmph[a]*harmph[a]*conj(harmph[a+1]*harmph[a-1]);ph.add(z.real(),z.imag());
  }
  cx avg={},avg2={};
  for(int a=1;a<=5;a++)for(int b=a;b+a<=nh;b++){
   cx z=harmph[a]*harmph[b]*conj(harmph[a+b]);avg+=z;
   if(a<=2)avg2+=z;
  }
  ph.add(avg.real(),avg.imag(),avg2.real(),avg2.imag());
  // approximate minimum-phase vocal-tract component from the sampled
  // spectral envelope; form another set of biphase variables on residual
  // excitation. Also permit a dependence of phase fingerprint on F0.
  float loga[nh+1],mid=0;
  for(int i=1;i<=nh;i++){
   loga[i]=lg(amps[i]+.003f*tot+.00025f);mid+=loga[i]/nh;
  }
  loga[0]=loga[1];cx residual[nh+1];
  for(int i=1;i<=10;i++){
   float phas=0;
   for(int j=-nh;j<=nh;j++){
    int d=i-j;float a=(loga[abs(j)]-mid);
    phas+=d/(.12f+float(d*d))*a;
   }
   residual[i]=harmph[i]*polar(1.f,phas*.26f);
  }
  for(int a=1;a<=3;a++)for(int i=a;a+i<=10;i++){
   auto r=residual[a]*residual[i]*conj(residual[a+i]);ph.add(r.real(),r.imag());
   if(a==1||i<=4){
    cx z=harmph[a]*harmph[i]*conj(harmph[a+i]);
    float u=l2(p/150.f);ph.add(z.real()*u,z.imag()*u);
    float d=loga[1]-loga[2];ph.add(z.real()*d,z.imag()*d);
    if(a==1){float g=loga[i+1]-loga[i];ph.add(z.real()*g,z.imag()*g);}
   }
  }
  float eps=.002f*tot+.0005f;
  space.add(m.le,m.la,m.lh,m.tilt,m.voiced,m.bright,m.low,m.cent,m.peaky,m.peak,m.first,m.env,m.la-m.le,m.env-m.le,m.la-m.lh);
  space.add(l2(hi+eps),l2(vhi+eps),l2(lt+eps),l2(hi+eps)-m.la,l2(vhi+eps)-l2(hi+eps),l2(lt+eps)-m.la,rich/(tot+eps));
  for(int j=1;j<=nh;j++)space.add(l2(amps[j]+eps)-m.la,amps[j]/(tot+eps));
  for(int i=0;i<NB;i++)space.add(m.b[i],exp2f(.6f*m.b[i]));
  // coarsened spectral envelope shape interactions
  for(int i=0;i<NB;i+=3)for(int j=0;j<=i;j+=3)space.add(m.b[i]*m.b[j]);
  // Channel coloration and harmonic-to-aperiodic spectral contrast
  float agg[16]={},harmonics[16]={},all=0;
  for(int i=0;i<K;i++){
   float f=i*df,mag=abs(y[i]);int b=min(15,i/16);
   float k=expkernel((f-harm(f,p)*p)/(20.f+.008f*f));
   agg[b]+=mag;harmonics[b]+=mag*k;all+=mag;
  }
  for(int i=0;i<16;i++){
   float a=l2(harmonics[i]+.002f)-l2(agg[i]+.002f),b=l2(agg[i]+.002f)-l2(all+.1f);
   space.add(a,b,a*b);
  }
  float ren=1/(tot+eps);
  for(int i=1;i<=8;i++){
   float f=loga[i]-lg(tot+eps);
   space.add(f*f,f*m.le,f*m.tilt,expf(.38f*f));
   if(i<8)space.add(abs(loga[i]-loga[i+1]));
  }
  for(int i=0;i<NB;i+=2){float r=m.b[i];space.add(r*m.le,r*m.tilt,r*m.cent*.002f);}
  // Phase characteristics depend on pitch, on the first formant and
  // on glottal shape. Supply interaction terms for the scatter analysis.
  for(int i=1;i<=3;i++)for(int j=i;j+i<=8;j++){
   cx c=residual[i]*residual[j]*conj(residual[i+j]);cx b=harmph[i]*harmph[j]*conj(harmph[i+j]);
   float a=l2(p/145.f);
   ph.add(a*c.real(),a*c.imag(),sq(a)*b.real(),sq(a)*b.imag());
   if(i==1&&j<=5){
    ph.add(m.tilt*c.real(),m.tilt*c.imag(),m.le*c.real(),m.le*c.imag());
    for(float z:{loga[1]-loga[3],loga[2]-loga[3],loga[2]-mid,loga[j]-mid,loga[j+1]-mid})ph.add(b.real()*z,b.imag()*z);
    cx z=b*b;ph.add(z.real()*a,z.imag()*a);
   }
  }
  for(int i=1;i<=7;i++)for(int j=i;j<=min(i+3,8);j++){
   cx z=harmph[i]*harmph[j+1]*conj(harmph[i+1]*harmph[j]);
   if(i<j)ph.add(z.real(),z.imag());
  }
  // spectral tilt, harmonic and local modulation features
  auto at=[&](int u)->const Desc&{return v.v[max(0,min(l.T-1,u))];};
  space.add(sec?s.g:s.h,sec?s.h:s.g);
  for(int r:{1,3,6}){
   auto &a=at(t-r).a,&b=at(t+r).a;
   space.add(abs(a.le-b.le),abs(m.le*2-a.le-b.le),abs(a.lp-b.lp),abs(2*m.lp-a.lp-b.lp),dist(a.b,b.b),min(a.pr,b.pr));
  }
 }
};
// Scatter of the difference between the two speakers' weighted means,
// normalized by scatter of frame features around mixture mean.
using vd=vector<double>;
struct Scatter {
 int M=0,n=0;
 vd B,W;
 void add(const Data &d){
  int m=d.dim();if(m==0)return;
  if(M==0){M=m;W.resize(m*m);B.resize(m*m);}
  double cnt[2]={};vd mu(m*2);
  for(int i=0;i<d.size();i++){
   int r=d.Y[i]>0;cnt[r]+=d.W[i];for(int j=0;j<m;j++)mu[j+r*m]+=d.W[i]*d.X[i*m+j];
  }
  if(min(cnt[0],cnt[1])<2.)return;
  vf delta(m),middle(m);
  for(int j=0;j<m;j++){
   double a=mu[j]/cnt[0],b=mu[j+m]/cnt[1];delta[j]=.5*(a-b);middle[j]=.5*(a+b);
  }
  n++;
  for(int j=0;j<m;j++)for(int k=0;k<m;k++)B[j*m+k]+=delta[j]*delta[k];
  vf buf(m*m),row(m);
  for(int i=0;i<d.size();i++){
   float scale=sqrt(.5f*d.W[i]/cnt[d.Y[i]>0]);
   for(int j=0;j<m;j++)row[j]=(d.X[i*m+j]-middle[j])*scale;
   for(int j=0;j<m;j++){
    float a=row[j];
    #pragma omp simd
    for(int k=0;k<=j;k++)buf[j*m+k]+=row[k]*a;
   }
  }
  for(int j=0;j<m;j++)for(int k=0;k<m;k++)W[j*m+k]+=j>=k?buf[j*m+k]:buf[k*m+j];
 }
 void merge(const Scatter &s){
  if(n==0){*this=s;return;}
  if(!s.n)return;
  for(int i=0;i<W.size();i++){W[i]+=s.W[i];B[i]+=s.B[i];}n+=s.n;
 }
};
const int D=24;
using Vector=array<float,D>;
struct Proj {
 Vector lam;int m;vf mat;
 void fit(const Scatter &s,float reg){
  m=s.M;int n=m;vd w=s.W,b=s.B;
  for(int j=0;j<n*n;j++){w[j]/=s.n;b[j]/=s.n;}
  for(int j=0;j<n;j++)w[j*n+j]=w[j*n+j]*(1+reg)+1.e-9;
  vd A(n*n);
  // symmetric elimination to whiten W; A rows are whitening filters
  for(int j=0;j<n;j++)A[j*n+j]=1;
  for(int i=0;i<n;i++){
   double u=sqrt(max(w[i*n+i],1.e-12));
   for(int k=0;k<n;k++){A[i*n+k]/=u;w[i*n+k]/=u;}
   for(int j=i+1;j<n;j++){
    double f=w[i*n+j];
    for(int k=0;k<n;k++){A[j*n+k]-=A[i*n+k]*f;w[j*n+k]-=w[i*n+k]*f;}
   }
  }
  vd tmp(n*n),C(n*n);
  for(int i=0;i<n;i++)for(int j=0;j<n;j++)for(int k=0;k<n;k++)tmp[i*n+k]+=A[i*n+j]*b[j*n+k];
  for(int i=0;i<n;i++)for(int j=0;j<n;j++)for(int k=0;k<n;k++)C[i*n+j]+=tmp[i*n+k]*A[j*n+k];
  for(int it=0;it<50;it++){
   double mx=0;
   for(int i=0;i<n;i++)for(int j=0;j<i;j++){
    double a=C[i*n+i],b=C[j*n+j],v=C[i*n+j];mx=max(mx,abs(v));if(abs(v)<1.e-12)continue;
    double t=.5*atan2(2*v,a-b);double c=cos(t),s=sin(t);
    auto rotate=[&](double&u,double&v){double x=c*u+s*v;v=c*v-s*u;u=x;};
    for(int k=0;k<n;k++){rotate(A[i*n+k],A[j*n+k]);rotate(C[i*n+k],C[j*n+k]);}
    for(int k=0;k<n;k++)rotate(C[k*n+i],C[k*n+j]);
   }
   if(mx<1.e-10)break;
  }
  mat.resize(m*D);vi idx(m);iota(idx.begin(),idx.end(),0);sort(idx.begin(),idx.end(),[&](int i,int j){return C[i*n+i]>C[j*n+j];});
  cerr<<"Eigenvalues ("<<s.n<<" x "<<m<<"): ";
  for(int i=0;i<D;i++){
   int j=idx[i];lam[i]=C[j*n+j];cerr<<fixed<<setprecision(3)<<lam[i]<<" ";
   for(int k=0;k<n;k++)mat[i*n+k]=A[j*n+k];
  }
  cerr<<endl;
 }
 void project(const Feat&f,Vector&z)const{
  assert(f.n==m);for(int i=0;i<D;i++){
   float a=0;for(int j=0;j<m;j++)a+=f.v[j]*mat[i*m+j];z[i]=a;
  }
 }
};
struct Space {
 vector<Vector>X,Y,S,Z,V;
 Vector scale;
 void setup(const Views&v,const Proj&p){
  int T=v.T;float sum=0;Vector avg={};
  for(int i=0;i<T;i++){
   float w=sqrt(v.v[i].wt)*(.12f+v.v[i].a.pr);sum+=w;
   for(int j=0;j<D;j++)avg[j]+=w*X[i][j];
  }
  for(int j=0;j<D;j++){
   avg[j]/=sum;scale[j]=p.lam[j]/(1.05f-p.lam[j]);
  }
  for(auto &a:X)for(int j=0;j<D;j++)a[j]=cl(a[j]-avg[j],-3.2f,3.2f);
  // relative speaker representation, use the inverse evidence from
  // time-frequency regions assigned to the competing pitch as well
  Z.resize(T);V.resize(T);
  for(int i=0;i<T;i++){
   auto &u=v.v[i];
   for(int j=0;j<D;j++){
    S[i][j]=cl(S[i][j]-avg[j],-3.2f,3.2f);
    Z[i][j]=(.18f+u.a.pr)*X[i][j]-.8f*u.b.pr*S[i][j];
   }
  }
  for(int t=0;t<T;t++){
   float sw=0,lp=v.v[t].a.lp,lq=v.v[t].b.lp;
   for(int i=max(0,t-16);i<=min(T-1,t+16);i++){
    float dt=abs(i-t);auto &u=v.v[i];
    float w=.057f+.021f*dt;
    float a=u.a.pr*expkernel((u.a.lp-lp)/w),b=u.b.pr*expkernel((u.b.lp-lp)/w);
    float c=u.a.pr*expkernel((u.a.lp-lq)/w),d=u.b.pr*expkernel((u.b.lp-lq)/w);
    float r=(a-b)*(.18f+v.v[t].a.pr)+(d-c)*v.v[t].b.pr;
    if(i==t)r=1;
    r*=expkernel(.115f*dt)*sqrt(u.wt);sw+=abs(r);
    for(int j=0;j<D;j++)V[t][j]+=r*Z[i][j];
   }
   for(int j=0;j<D;j++)V[t][j]/=sw+1.e-8;
  }
  Y.resize(T);
  for(int t=0;t<T;t++){
   float sw=0,lp=v.v[t].a.lp;
   for(int i=max(0,t-13);i<=min(T-1,t+13);i++){
    float dt=abs(i-t);auto &u=v.v[i];
    float a=expkernel((u.a.lp-lp)/(.065f+.025f*dt));
    float b=u.b.pr*expkernel((u.b.lp-lp)/(.065f+.025f*dt));
    float w=(a-.8f*b)*expkernel(.13f*dt)*(.15f+u.a.pr)*sqrt(u.wt);sw+=abs(w);
    for(int j=0;j<D;j++)Y[t][j]+=w*X[i][j];
   }
   for(int j=0;j<D;j++)Y[t][j]/=sw+1.e-8;
  }
 }
 void compare(const Vector&a,const Vector&b,Feat&f)const{
  float u=0,x=0,y=0,r=0,hi=0,z=0,low=0;
  for(int j=0;j<D;j++){
   float v=a[j]*b[j];float w=scale[j];
   u+=v*w;r+=v;hi+=v*w*w;
   x+=sq(a[j])*w;y+=sq(b[j])*w;
   z+=sq(a[j]-b[j]);if(j>=2)low+=v*w;
  }
  f.add(u,x+y-2*u,u/sqrt(x*y+1.e-9f),r,hi,z,low,a[0]*b[0],a[1]*b[1]);
 }
};
struct Person {
 Space timbre,phase;
 void init(const Wave&w,const Local&l,const Views&v,const Proj&emb,const Proj&pha){
  FeatureMaker mk;Feat a,b;timbre.X.resize(l.T);phase.X.resize(l.T);phase.S.resize(l.T);timbre.S.resize(l.T);
  for(int i=0;i<l.T;i++){
   mk.features(w,l,v,i,a,b);emb.project(a,timbre.X[i]);pha.project(b,phase.X[i]);
   mk.features(w,l,v,i,a,b,true);emb.project(a,timbre.S[i]);pha.project(b,phase.S[i]);
  }
  timbre.setup(v,emb);phase.setup(v,pha);
 }
 void features(int i,int j,Feat&f)const{
  for(auto *p:{&timbre,&phase}){
   p->compare(p->X[i],p->X[j],f);p->compare(p->Y[i],p->Y[j],f);
   p->compare(p->Z[i],p->Z[j],f);p->compare(p->V[i],p->V[j],f);
  }
 }
};
void embedtrain(const Wave&w,const Local&l,const Views&v,Scatter &sa,Scatter&sb){
 Data da,db;FeatureMaker mk;Feat a,b;
 for(int t=0;t<l.T;t+=3){
  auto &q=l.fr[t];float wt=sqrt(abs(q.target))*(.1f+q.h);
  if(wt<.01f)continue;
  mk.features(w,l,v,t,a,b);
  da.add(a,q.target,wt);db.add(b,q.target,wt);
 }
 sa.add(da);sb.add(db);
}
