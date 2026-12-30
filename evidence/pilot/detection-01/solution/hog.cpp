#include "base.h"
namespace hog {
// pyramid of contrast sensitive/insensitive block-normalized gradient histograms
const int Z=9, NF=32;
struct Cell{float f[NF];};
struct Level{
 float step;
 int w,h;vector<Cell> c;
 Level(int W,int H,const uint8_t*ori,const float*mag,float s,float scale){
  // cell centers 0.5*s,... plus one for padding
  w=irnd(W/s)+2;h=irnd(H/s)+2;step=s*scale;c.resize(w*h);
  vector<int> u(W);vector<float> t(W);
  for(int x=1;x<W-1;x++) {float v=(x+.5f)/s+.5f;u[x]=int(v);t[x]=v-u[x];}
  for(int y=1;y<H-1;y++){
   float v=(y+.5f)/s+.5f;int b=int(v);float f=v-b;
   for(int x=1,i=y*W+1;x<W-1;x++,i++){
    Cell *p=&c[b*w+u[x]];int j=ori[i];float a=mag[i]*t[x],d=mag[i]-a;
    p[0].f[j]+=d*(1-f);p[1].f[j]+=a*(1-f);p[w].f[j]+=d*f;p[w+1].f[j]+=a*f;
   }
  }
  vector<float> n(c.size());
  for(int y=1;y<h-1;y++)for(int x=1;x<w-1;x++){
   int k=y*w+x;float *z=c[k].f;
   for(int j=0;j<9;j++){z[j+18]=z[j]+z[j+9];n[k]+=sqr(z[j+18]);}
  }
  for(int y=0;y<h;y++)for(int x=0;x<w;x++){
   int k=y*w+x;float *a=c[k].f;
   if(!y||!x||x==w-1||y==h-1){fill(a,a+31,0);a[31]=.34f;continue;}
   float *z=&n[k];
   float t1=0,t2=0,t3=0,t4=0;
   float n1=1.f/sqrtf(z[0]+z[1]+z[w]+z[w+1]+16);
   float n2=1.f/sqrtf(z[0]+z[1]+z[-w]+z[-w+1]+16);
   float n3=1.f/sqrtf(z[0]+z[-1]+z[w]+z[w-1]+16);
   float n4=1.f/sqrtf(z[0]+z[-1]+z[-w]+z[-w-1]+16);
   #pragma omp simd reduction(+:t1,t2,t3,t4)
   for(int j=0;j<18;j++){
    float v=a[j],h1=min(v*n1,.2f),h2=min(v*n2,.2f),h3=min(v*n3,.2f),h4=min(v*n4,.2f);
    a[j]=.5f*(h1+h2+h3+h4);t1+=h1;t2+=h2;t3+=h3;t4+=h4;
   }
   for(int j=18;j<27;j++){
    float v=a[j];a[j]=.5f*(min(v*n1,.2f)+min(v*n2,.2f)+min(v*n3,.2f)+min(v*n4,.2f));
   }
   a[27]=t1*.2357f;a[28]=t2*.2357f;a[29]=t3*.2357f;a[30]=t4*.2357f;
  }
 }
 inline void feature(Box a,int side,byteu *out){
  float sx=a.w()/(step*(side-2)),sy=a.h()/(step*(side-2));
  float x0=a.x/step+.5f-.5f*sx,y0=a.y/step+.5f-.5f*sy;
  float u[32];int I[32];
  for(int x=0;x<side;x++){
   float v=min(float(w-1),max(0.f,x0+sx*x));int i=min(int(v),w-2);u[x]=v-i;I[x]=i;
  }
  for(int y=0;y<side;y++){
   float v=min(float(h-1),max(0.f,y0+sy*y));int j=min(int(v),h-2);v-=j;
   Cell *p=c.data()+j*w;
   for(int x=0;x<side;x++){
    float t=u[x]; Cell *r=p+I[x];
    #pragma omp simd
    for(int i=0;i<32;i++){
     float u0=r[0].f[i]*(1-t)+r[1].f[i]*t,u1=r[w].f[i]*(1-t)+r[w+1].f[i]*t;
     out[i]=min(255,irnd((u0*(1-v)+u1*v)*580.f));
    }
    out+=32;
   }
  }
 }
};
void grad(int w,int h,const byteu *im,uint8_t*ori,float *mag){
 float xx[9],yy[9];for(int i=0;i<9;i++){xx[i]=cosf(i*(M_PI/9));yy[i]=sinf(i*(M_PI/9));}
 for(int y=1;y<h-1;y++){
  #pragma omp simd
  for(int x=1;x<w-1;x++){
   int k=y*w+x;const byteu*p=im+k*3;float dx=0,dy=0,g=-1;
   for(int c=0;c<3;c++){
    float dx0=p[c+3]-p[c-3],dy0=p[c+w*3]-p[c-w*3];
    float a=dx0*dx0+dy0*dy0;
    if(a>g){dx=dx0;dy=dy0;g=a;}
   }
   float best=-1;int o=0;
   for(int i=0;i<9;i++){float s=dx*xx[i]+dy*yy[i];if(abs(s)>best){best=abs(s);o=s<0?i+9:i;}}
   ori[k]=o;mag[k]=sqrtf(g);
  }
 }
}
extern "C" void hog(int W,int H,const byteu* im,Box*b,int n,int side,byteu*out){
 if(!n)return;
 vector<byteu> buf,ori(W*H);vector<float>mag(W*H);
 vector<Level> l;
 for(int s=1;s<=16 && min(W,H)>=6;s*=2){
  grad(W,H,im,ori.data(),mag.data());
  for(int i=0;i<5;i++)l.emplace_back(W,H,ori.data(),mag.data(),3.f*exp2f(i*.2f),s);
  vector<byteu> d((W/2)*(H/2)*3);
  for(int y=0;y<H/2;y++)for(int x=0;x<W/2;x++)for(int j=0;j<3;j++){
   auto p=im+(y*2*W+2*x)*3+j;
   d[(y*(W/2)+x)*3+j]=(int(p[0])+p[3]+p[3*W]+p[3*W+3]+2)/4;
  }
  buf.swap(d);im=buf.data();W/=2;H/=2;
 }
 for(int i=0;i<n;i++){
   float s=sqrtf(b[i].a())/(side-2);
   int j=min((int)l.size()-1,max(0,irnd(log2f(s/3)*5.f)));
   if(j>=0)l[j].feature(b[i],side,out+i*side*side*NF);
   else memset(out+i*side*side*NF,0,side*side*NF);
 }
}
// edge and boundary contrast statistics
struct Integral {
 int w,h;vector<float>a;
 Integral(int w,int h):w(w),h(h),a((w+1)*(h+1)){}
 void build(const vector<float>&z){
  for(int j=0;j<h;j++){
   float t=0;float*p=a.data()+j*(w+1)+1;
   for(int i=0;i<w;i++){t+=z[j*w+i];p[i+w+1]=p[i]+t;}
  }
 }
 float score(Box b){
  int x=clamp(irnd(b.x),0,w),y=clamp(irnd(b.y),0,h),X=clamp(irnd(b.X),0,w),Y=clamp(irnd(b.Y),0,h);
  return a[y*(w+1)+x]-a[y*(w+1)+X]-a[Y*(w+1)+x]+a[Y*(w+1)+X];
 }
};
extern "C" void edge(int W,int H,const byteu *lab,Box*b,int n,float* f){
 vector<float> ax(W*H),ay(W*H),z(W*H);
 for(int y=1;y<H-1;y++)for(int x=1;x<W-1;x++){
  int i=y*W+x;const byteu*p=lab+i*3;float u=0,v=0;
  for(int c=0;c<3;c++){u+=sqr(p[c+3]-p[c-3]);v+=sqr(p[c+W*3]-p[c-W*3]);}
  float t=1.f/(u+v+324.f);ax[i]=u*t;ay[i]=v*t;z[i]=(u+v)*t;
 }
 Integral U(W,H),V(W,H),Z(W,H);U.build(ax);V.build(ay);Z.build(z);
 for(int i=0;i<n;i++,f+=16){
  Box a=b[i],d=a.extend(.12f).clip(W,H),s=a.extend(-.12f);
  float e=Z.score(a);f[0]=e/a.a();f[1]=U.score(a)/(1+e);f[2]=(Z.score(d)-e)/(1+d.a()-a.a());f[3]=Z.score(s)/s.a();
  float span=clamp(sqrtf(a.a())*.035f,2.f,12.f);
  for(int k=0;k<4;k++){
   int side=k%2;float x=k==0?a.x:k==1?a.y:k==2?a.X:a.Y;
   Box u=side?Box{a.x,x-span,a.X,x+span}:Box{x-span,a.y,x+span,a.Y};
   float p=(side?V:U).score(u),q=(side?U:V).score(u);
   f[4+k]=p/u.a();f[8+k]=q/u.a();
   f[12+k]=x;
  }
 }
}
}
