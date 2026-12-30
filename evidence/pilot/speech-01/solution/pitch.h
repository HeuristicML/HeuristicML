#pragma once
#include "sound.h"
// harmonic salience parameters
const int Oct=80, G=Oct*3+1;
const float Pmin=54.f;
float fre[G],freinv[G];
void pitch_init(){for(int i=0;i<G;i++){fre[i]=Pmin*exp2f(i/float(Oct));freinv[i]=1.f/fre[i];}}
inline float pitchindex(float f){return l2(f/Pmin)*Oct;}
inline float expkernel(float d){float a=max(0.f,1.f-.03125f*d*d);a*=a;a*=a;a*=a;return a*a;}
inline float bandwidth(float f){return 9.0f+.006f*f;}
inline int harm(float f,float p){return max(1,int(f/p+0.5f));}
inline float kern(float f,float p){return expkernel((f-p*harm(f,p))/bandwidth(f));}
struct Peak {float f,a,w,pow,idw;int i;};
struct Candle {
 float f=0,s=-2,qual=0,second=0;
 int i=0;
};
struct PF {
 vector<Peak> v;vector<Candle> choices;
 float sal[G],power=0,suma=0,high=0;
 float pitch=0,pitch2=0,prob=0,prob2=0;
 void init(const ST &z){
  float ps[K];power=0;
  for(int i=0;i<K;i++){ps[i]=norm(z[i]);power+=ps[i];}
  float mx=*max_element(ps,ps+K);
  float floor=max(2.e-8f,mx*.00006f);
  suma=high=0;v.reserve(38);
  for(int i=2;i<K-1;i++)if(ps[i]>=floor&&ps[i]>=ps[i+1]&&ps[i]>ps[i-1]){
   float m=lg(ps[i]);float l=max(lg(ps[i-1])-m,-4.f),r=max(lg(ps[i+1])-m,-4.f);
   float d=.5f*(l-r)/(l+r-1.e-8f);float f=(i+d)*df;
   float a=sqrt(ps[i]*(1.f+.25f*(r-l)*d));
   float w=sqrt(a*sqrt(a)*(1+f*.0012f));
   v.push_back({f,a,w,ps[i],1.f/bandwidth(f),i});suma+=a;high+=w;
  }
  if(v.empty()){v.push_back({125,1.e-6,1.e-5,1.e-12,1.f/10,8});suma=1.e-6;high=1.e-5;}
  float inva=.48f/suma,invw=.52f/high;
  fill(sal,sal+G,0);
  for(auto pk:v){
   float f=pk.f,id=pk.idw,w=pk.a*inva+pk.w*invw;
   float expect=1.95f/id;
   #pragma omp simd
   for(int j=0;j<G;j++){
    float a=fre[j],b=freinv[j];
    float n=max(1.f,nearbyintf(f*b));
    float e=expkernel((f-a*n)*id);
    float base=min(.72f,expect*b);
    sal[j]+=w*((e-base)*(1.f-.008f*min(n,28.f)));
   }
  }
  choices.reserve(18);
  for(int i=0;i<G;i++)if((!i||sal[i]>=sal[i-1])&&(i==G-1||sal[i]>sal[i+1])){
   float b=sal[i],delta=0;
   if(i&&i+1<G){float l=sal[i-1]-b,r=sal[i+1]-b;delta=.5f*(l-r)/(l+r-1.e-9f);b+=.25f*(r-l)*delta;}
   choices.push_back({fre[i]*(1.f+delta*(.69314718f/Oct)),b,0,0,i});
  }
  sort(choices.begin(),choices.end(),[](auto &a,auto &b){return a.s>b.s;});
  if(choices.size()>15)choices.resize(15);
 }
 float nearSal(int i,int d)const{return *max_element(sal+max(0,i-d),sal+min(G,i+d+1));}
};
struct CleanP {float f=0,conf=0,power=0;};
// Estimate reference F0 with harmonic candidates and Viterbi (training only)
vector<CleanP> cleanPitch(const vf &x,int T){
 vector<PF> v(T);vector<array<int,16>> back(T);
 float last[16]={};
 for(int t=0;t<T;t++){
  ST z;ft.fft(x,t,z);auto &a=v[t];a.init(z);
  float cur[16]={};
  int np=t?v[t-1].choices.size():0;
  float allow=.20f+.14f*cl(-.2f*lg(a.power)-.6f);
  for(int j=0;j<=a.choices.size();j++){
   float p=j?a.choices[j-1].f:0;
   float best=-1e10;int idx=0;
   for(int k=0;k<=np;k++){
    float q=k?v[t-1].choices[k-1].f:0;
    float dst=abs(p-q)/(max(p,q)+1);
    float cost=j&&k?(.29f*min(1.f,dst*4.8f)+.07f*min(1.f,dst*20)):((j||k)?.22f:0);
    if(last[k]-cost>best){best=last[k]-cost;idx=k;}
   }
   back[t][j]=idx;
   float s=j?(a.choices[j-1].s-allow-.08f*cl((p-320)/100)-.07f*cl((85-p)/25)):0;
   cur[j]=best+s;
  }
  copy(cur,cur+16,last);
 }
 int j=max_element(last,last+1+v.back().choices.size())-last;
 vector<CleanP> out(T);
 for(int t=T-1;t>=0;t--){
  float conf=j?cl((v[t].choices[j-1].s-.035f)/.35f):0;
  out[t]={j?v[t].choices[j-1].f:0,conf,v[t].power};j=back[t][j];
 }
 return out;
}
struct Truth {
 CleanP a,b;
 float ps()const{return a.power+b.power+1.e-10;}
 float primary(float f,bool secondary=false,int omit=0)const{
  float y=0;
  for(int u:{1,-1})if(u!=omit){auto p=u>0?a:b;
   float d=abs(f-p.f)/(.019f*p.f+1.5f);
   float val=expkernel(.8f*max(0.f,d-.55f))*p.conf;
   val*=secondary?cl(sqrt(p.power/ps())*4):sqrt(p.power/ps());
   y=max(y,val);
  }
  return y;
 }
 int orient(float f)const{
  float x=primary(f,false,-1)-primary(f,false,1)+.17f*(a.power-b.power)/ps();
  return x>0?1:-1;
 }
};
struct Track {
 vector<PF> fr;
 vector<Truth> truth;
 int T;
 void init(const Wave &w,bool withTruth=true){
  T=w.T;fr.resize(T);
  for(int t=0;t<T;t++){ST z;ft.fft(w.x,t,z);fr[t].init(z);}
  if(withTruth&&w.ref()){
   auto a=cleanPitch(w.a,T),b=cleanPitch(w.b,T);truth.resize(T);
   for(int t=0;t<T;t++)truth[t]={a[t],b[t]};
  }
 }
 void features(int t,int j,Feat &x,bool other){
  auto &s=fr[t];auto &c=s.choices[j];float p=c.f;
  x.n=0;
  x.add(c.s,p,j,s.choices[0].s,c.s-s.choices[0].s,s.power,s.suma,s.high,s.v.size());
  int u=c.i;
  x.add(s.sal[max(0,u-5)],s.sal[min(u+5,G-1)],s.nearSal(max(0,u-Oct),3),s.nearSal(min(G-1,u+Oct),3));
  for(int lag:{1,3,8}){
   float lo=1000,hi=-1000,mean=0,tot=0,ratio=0;
   for(int off:{-lag,lag}){
    auto &q=fr[min(T-1,max(0,t+off))];
    float h=q.nearSal(u,lag+2);hi=max(hi,h);lo=min(lo,h);mean+=h;
    tot+=h-q.choices[0].s;ratio+=q.power;
   }
   x.add(lo,hi,mean,tot,ratio/(s.power+1.e-9f));
  }
  float a=0,ps=0,ws=0,odd=0,oddw=0,high=0,first=0,firstd=0,second=0,th=0,four=0,ev=0,ns=0;
  float cnt=0,sh=0,dist=0,half=0,low=0,neg=0;
  float p2=s.pitch;
  float resall=0,res=0,resw=0,resallw=0,respow=0,resallp=0,over=0,resa=0,resp=0;
  for(auto &z:s.v){
   int n=harm(z.f,p); float d=(z.f-p*n)*z.idw;
   float h=expkernel(d),val=z.a*h;
   a+=val;ws+=z.w*h;ps+=z.pow*h;
   if(n%2){odd+=val;oddw+=z.w*h;}else ev+=val;
   if(n>=5)high+=val;
   if(n==1&&val>first){first=val;firstd=abs(z.f-p);}if(n==2)second+=val;if(n==3)th+=val;if(n==4)four+=val;
   cnt+=h;sh+=z.a*expkernel(d*2.3f);dist+=d*d*val;half+=z.a*expkernel(2*d);
   if(z.f<p*.84f)neg+=z.a;
   low+=h*z.w*(n<=5);ns+=n*val;
   if(other){
    float e=kern(z.f,p2);float r=1.f-e;
    resall+=z.a*r;res+=val*r;resw+=z.w*h*r;resallw+=z.w*r;respow+=z.pow*h*r;resallp+=z.pow*r;
    over+=val*e;resa+=val*(e<.25f);resp+=val*sq(r);
   }
  }
  float inv=1.f/s.suma,invw=1.f/s.high,ia=1.f/(a+1.e-9f);
  x.add(a*inv,ps/(s.power+1.e-10),ws*invw,odd*inv,oddw*invw,high*inv,first*inv,firstd,second*inv,th*inv,four*inv,ev*inv,ns*ia,cnt,sh*inv,sh*ia,dist*ia,low*invw,neg*inv,a,odd,first);
  if(other){
   x.add(s.pitch,s.prob,c.qual,min(s.pitch,p)/max(s.pitch,p),abs(s.pitch-p),abs(p-2*p2),abs(2*p-p2));
   x.add(resall*inv,res*inv,resw*invw,resallw*invw,respow/(s.power+1.e-8f),resallp/(s.power+1.e-8f),over*ia,resa*inv,resp*inv,res/(resall+1e-9),resw/(resallw+1e-9),respow/(resallp+1e-9));
  }
 }
 void choose(const Forest &m,bool other,Data *out=nullptr,Rng *r=nullptr,int stride=1){
  Feat x;
  for(int t=0;t<T;t++){
   auto &s=fr[t];
   if(out&&(*r)(stride))continue;
   float best=-1;int k=-1;
   for(int j=0;j<s.choices.size();j++){
    auto &c=s.choices[j];
    if(other && abs(c.f-s.pitch)<.043f*s.pitch+1)continue;
    if(j>=10||(j>=5&&c.s<-.06f)||(!other&&c.s<s.choices[0].s-.46f))break;
    features(t,j,x,other);
    if(out){
     Truth q=truth[t]; float y=q.primary(c.f,other,other?q.orient(s.pitch):0);
     out->add(x,y,.15f+min(3.f,sqrt(s.power)));
    }else {
     float sc=m(x);
     (other?c.second:c.qual)=sc;
     if(sc>best){k=j;best=sc;}
    }
   }
   if(!out){
    if(other){s.pitch2=k>=0?s.choices[k].f:150;s.prob2=max(0.f,best);}
    else {s.pitch=s.choices[k].f;s.prob=best;}
   }
  }
 }
};
