#pragma once
#include "setup.h"
#ifndef WIN
#define WIN 400
#define HOP 80
#endif
const int N=512,L=WIN,H=HOP,K=N/2+1;
const float df=8000.f/N;
using cx=complex<float>;
using ST=array<cx,K>;using Spec=array<float,K>;
struct FFT {
 fftwf_plan p,q;
 float win[L],norm;
 void init(){
  float temp[N];ST ft;unsigned flags=FFTW_ESTIMATE | FFTW_UNALIGNED;
  p=fftwf_plan_dft_r2c_1d(N,temp,(fftwf_complex*)ft.data(),flags);
  q=fftwf_plan_dft_c2r_1d(N,(fftwf_complex*)ft.data(),temp,flags);
  float s=0;for(int i=0;i<L;i++){win[i]=.5f-.5f*cos((i+.5f)*2*pi/L);s+=sq(win[i]);}
  norm=sqrt(2.f/(N*s));
 }
 void fft(const vf&x,int t,ST&y) const{
  float a[N]={};int m=t*H-L/2;
  for(int i=max(0,-m);i<min(L,int(x.size())-m);i++)a[i]=win[i]*x[i+m]*norm;
  fftwf_execute_dft_r2c(p,a,(fftwf_complex*)y.data());
 }
 void add(ST&s,int t,vf&y,vf&cnt) const{
  float a[N];fftwf_execute_dft_c2r(q,(fftwf_complex*)s.data(),a);int m=t*H-L/2;
  for(int i=max(0,-m);i<min(L,int(y.size())-m);i++){y[m+i]+=a[i]*win[i]/(N*norm);cnt[m+i]+=sq(win[i]);}
 }
} ft;
inline float dot(cx a,cx b){return a.real()*b.real()+a.imag()*b.imag();}
vf read_wav(string path){
 ifstream wav(path,ios::binary);if(!wav)throw runtime_error("bad wav "+path);
 char tag[4]; uint32_t len=0;wav.seekg(12);
 while(wav.read(tag,4)&&wav.read((char*)&len,4)&&memcmp(tag,"data",4)) wav.seekg((len+1)/2*2,ios::cur);
 if(!wav||len%2)throw runtime_error("wav format "+path);
 vector<int16_t> buf(len/2);wav.read((char*)buf.data(),len);
 return vf(buf.begin(),buf.end());
}
struct Wave {
 string name;vf x,a,b;float scale=1;
 int T=0;
 void load(string dir,string id,bool train){
  name=id;x=read_wav(dir+"/input/"+id+".wav");
  if(train){a=read_wav(dir+"/s1/"+id+".wav");b=read_wav(dir+"/s2/"+id+".wav");}
  double e=0;for(float s:x)e+=s*s;float g=sqrt(x.size()/(e+1));scale=1.f/(32768.f*g);
  for(vf*p:{&x,&a,&b})for(float &s:*p)s*=g;
  T=((int)x.size()+H/2)/H+1;
 }
 bool ref()const{return !a.empty();}
};
