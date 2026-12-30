#include "base.h"
namespace fv {
constexpr int DS=128, DC=96;
// Trilinearly binned dense gradient orientation histograms and local color moments
struct Pix { float z[16]; };
struct Dense {
 int w,h;
 vector<float> sift,col;
 vector<int> id;
 Dense(int w_,int h_,const byteu* lab,int mode):w((w_+7)/8),h((h_+7)/8){
  int W=w*8,H=h*8;
  int nloc=w*h*(mode?19:14);
  sift.reserve(nloc*DS);col.reserve(nloc*DC);id.reserve(nloc);
  vector<float> im(W*H*3);
  for(int y=0;y<H;y++)for(int x=0;x<W;x++){
   auto s=lab+3*(min(y,h_-1)*w_+min(x,w_-1));auto p=im.data()+3*(y*W+x);
   p[0]=float(s[0])-128;p[1]=(float(s[1])-128)*2;p[2]=(float(s[2])-128)*2;
  }
  for(int scale=1;scale<=4;scale*=2){
   vector<Pix> z(W*H);
   for(int y=0;y<H;y++)for(int x=0;x<W;x++){
    int i=y*W+x;auto b=z[i].z;auto p=im.data()+3*i;
    if(x>0&&x<W-1&&y>0&&y<H-1){
     float gx=p[3]-p[-3],gy=p[3*W]-p[-3*W];
     float o=atan2f(gy,gx)*(4.f/M_PI)+8.f,m=sqrtf(gx*gx+gy*gy);
     int j=int(o);float f=o-j;
     b[j%8]=m*(1-f);b[(j+1)%8]=m*f;
    }
    for(int k=0;k<3;k++){b[8+k]=p[k];b[11+k]=p[k]*p[k];}b[14]=1;
   }
   int stride=scale==4?2:4/scale;
   sample(W,H,z,scale,stride,4);
   if(scale==4)sample(W,H,z,scale,stride,8);
   if(mode>0||scale==1)sample(W,H,z,scale,stride,6);
   if(scale<4){
    for(int y=0;y<H/2;y++)for(int x=0;x<W/2;x++)for(int j=0;j<3;j++){
     auto p=im.data()+3*(2*y*W+2*x)+j;
     im[3*(y*W/2+x)+j]=(p[0]+p[3]+p[3*W]+p[3*W+3])*.25f;
    }
    W/=2;H/=2;
   }
  }
 }
 void sample(int W,int H,const vector<Pix>&z,int scale,int st,int r){
  int t=gcd(r,st),offset=st/2-3*r/2;
  int nx=W/st,ny=H/st,uw=(nx-1)*st/t+3*r/t+1,uh=(ny-1)*st/t+3*r/t+1;
  vector<Pix> tmp(uw*H),res(uw*uh);
  for(int y=0;y<H;y++)for(int i=0;i<uw;i++){
   int c=offset+t*i;float *u=tmp[y*uw+i].z;
   for(int x=max(0,c-r);x<min(W,c+r);x++){
    float wt=r-abs(x+.5f-c);auto a=z[y*W+x].z;
    #pragma omp simd
    for(int k=0;k<16;k++)u[k]+=wt*a[k];
   }
  }
  for(int j=0;j<uh;j++){
   int c=offset+t*j;
   for(int y=max(0,c-r);y<min(H,c+r);y++){
    float wt=r-abs(y+.5f-c);
    for(int i=0;i<uw;i++){
     auto a=tmp[y*uw+i].z;auto b=res[j*uw+i].z;
     #pragma omp simd
     for(int k=0;k<16;k++)b[k]+=wt*a[k];
    }
   }
  }
  int base=id.size();id.resize(base+nx*ny);sift.resize(id.size()*DS);col.resize(id.size()*DC);
  for(int y=0;y<ny;y++)for(int x=0;x<nx;x++){
    int i=base+y*nx+x;auto d=sift.data()+i*DS;auto l=col.data()+i*DC;
    id[i]=(y*st*scale/8)*w+x*st*scale/8;
    auto p=res.data()+(y*uw+x)*st/t;
    for(int a=0;a<4;a++)for(int b=0;b<4;b++){
     int j=a*4+b;auto f=p[(a*uw+b)*r/t].z;
     float wt=(a%3?1.f:.76f)*(b%3?1.f:.76f);
     for(int k=0;k<8;k++)d[8*j+k]=wt*f[k];
     float v=1.f/max(.1f,f[14]);
     for(int k=0;k<3;k++){
      float mean=f[8+k]*v;
      l[j*6+k]=mean*(k==0?.42f:1.f);
      l[j*6+3+k]=sqrtf(max(0.f,f[11+k]*v-mean*mean));
     }
    }
    float norm=dot(d,d,DS);float thr=.22f*sqrtf(norm);
    float z0=0;
    #pragma omp simd reduction(+:z0)
    for(int j=0;j<DS;j++){d[j]=min(d[j],thr);z0+=d[j];}
    float inv=1.f/max(z0,2.f*r*r*r*r);
    #pragma omp simd
    for(int j=0;j<DS;j++)d[j]=sqrtf(d[j]*inv);
  }
 }
};
extern "C" void sample(int W,int H,const byteu*lab,int n,int seed,float*s,float*c,int mode){
 Dense a(W,H,lab,mode);mt19937 rng(seed);
 for(int i=0;i<n;i++){
  int j=rng()%a.id.size();memcpy(s+i*DS,a.sift.data()+j*DS,DS*4);memcpy(c+i*DC,a.col.data()+j*DC,DC*4);
 }
}

struct GMM {
 int I,D,K;
 const float *P,*bias,*sg,*w,*b,*mu,*inv,*coef;
 void init(const float*p){
  I=irnd(p[0]);D=irnd(p[1]);K=irnd(p[2]);P=p+3;bias=P+I*D;sg=bias+D;w=sg+D;b=w+2*D*K;mu=b+K;inv=mu+D*K;coef=inv+D*K;
 }
 int F()const{return 2*D*K;}
 void encode(Dense &a,bool global,int mode,vector<float>&out){
  const float*x=I==DS?a.sift.data():a.col.data();int n=a.id.size();int d=F();
  const int step=1536;
  out.resize(global?12*d:(a.w+1)*(a.h+1)*d);
  vector<float> y(step*D),y2(step*2*D),s(step*K);
  for(int l=0;l<n;l+=step){
   int h=min(step,n-l);
   mm(h,D,I,x+l*I,P,y.data());
   for(int i=0;i<h;i++){
    float*z=y2.data()+i*2*D;
    #pragma omp simd
    for(int j=0;j<D;j++){
     float q=clamp(y[i*D+j]+bias[j],-5.f,5.f);z[j]=q;z[j+D]=q*q;
    }
   }
   mm(h,K,2*D,y2.data(),w,s.data());
   for(int i=0;i<h;i++){
    float*u=s.data()+i*K,*z=y2.data()+i*2*D;
    float best=-1.e30f;
    #pragma omp simd reduction(max:best)
    for(int k=0;k<K;k++){u[k]+=b[k];best=max(best,u[k]);}
    int id=a.id[l+i],j=id/a.w,r=id-j*a.w;
    if(global)id=((j*6+3)/a.h)*2+(r*2+1)/a.w;
    else id+=(a.w+2+j);
    float*o=out.data()+id*d;
    float mass=0;int inds[16],m=0;
    for(int k=0;k<K;k++)if(u[k]>best-4.6f&&m<16){inds[m++]=k;u[k]=expf(u[k]-best);mass+=u[k];}
    float scale=1.f/max(1.e-6f,mass);
    for(int q=0;q<m;q++){
     int k=inds[q];float v=scale*u[k]*coef[k];float*e=o+2*D*k;
     const float*t=mu+k*D,*rr=inv+k*D;
     #pragma omp simd
     for(int j=0;j<D;j++){
      float diff=clamp((z[j]-t[j])*rr[j],-5.f,5.f);
      e[j]+=v*diff;e[j+D]+=v*.70710678f*(diff*diff-1);
     }
    }
   }
  }
  if(!global){
   // convert to summed area table over cells
   vector<float> line(d);
   for(int i=1;i<=a.h;i++){
    fill(line.begin(),line.end(),0.f);
    for(int j=1;j<=a.w;j++){
     float*p=out.data()+(i*(a.w+1)+j)*d,*r=p-d*(a.w+1);
     #pragma omp simd
     for(int k=0;k<d;k++){line[k]+=p[k];p[k]=r[k]+line[k];}
    }
   }
  }
 }
};
static inline float power(float s){return copysignf(sqrtf(fabsf(s)),s);}
struct Pool {
 Dense&a;GMM g;
 const float *z;
 int d;
 vector<float> flip;
 Pool(Dense&a,const float*params):a(a){
  g.init(params);d=g.D*g.K;flip.resize(d,1.f);
  for(int i=0;i<d;i+=2*g.D)copy(g.sg,g.sg+g.D,flip.data()+i);
 }
 struct Rect {
  const float *p,*q,*r,*s;
  float val(int k)const{return p[k]+q[k]-r[k]-s[k];}
 };
 Rect rect(int x,int y,int X,int Y,int offset){
  auto p=z+offset*d;int stride=(a.w+1)*2*d;
  return {p+x*2*d+y*stride,p+X*2*d+Y*stride,p+X*2*d+y*stride,p+x*2*d+Y*stride};
 }
 inline void combine(float*out,Rect u,Rect v){
  #pragma omp simd
  for(int k=0;k<d;k++)out[k]=power(u.val(k))+flip[k]*power(v.val(k));
 }
 inline void ring(float*out,Box b,Box c){
  auto R=rect(clamp(irnd(c.x),0,a.w),clamp(irnd(c.y),0,a.h),clamp(irnd(c.X),0,a.w),clamp(irnd(c.Y),0,a.h),0);
  auto Q=rect(clamp(irnd(b.x),0,a.w),clamp(irnd(b.y),0,a.h),clamp(irnd(b.X),0,a.w),clamp(irnd(b.Y),0,a.h),0);
  #pragma omp simd
  for(int k=0;k<d;k++)out[k]=power(R.val(k)-Q.val(k))+flip[k]*power(R.val(k+d)-Q.val(k+d));
 }
 inline void grp(float*t,int n,byteu*y,float scale){
  float v=scale/sqrtf(dot(t,t,n)+.00001f);
  #pragma omp simd
  for(int i=0;i<n;i++)y[i]=min(255,max(0,int(128.5f+t[i]*v)));
 }
 void local(const vector<float>&r,Box *b,int n,int stride,int mode,byteu*y,float scale){
  z=r.data();vector<float> tmp(d*16);float*t=tmp.data();bool color=g.I==DC;
  for(int i=0;i<n;i++,y+=stride){
   byteu*out=y;Box bb=b[i].scale(.125f,.125f);
   for(int f=(color?2:4);f>=1;f/=2){
    float pad=f==4?.060f:f==2?.06f:-.018f;
    Box w=bb.extend(pad);int xx[5],yy[5];
    for(int j=0;j<=f;j++){
     xx[j]=clamp(irnd(w.x+w.w()*j/f),0,a.w);yy[j]=clamp(irnd(w.y+w.h()*j/f),0,a.h);
    }
    for(int j=0;j<f;j++)for(int k=0;k<f;k++){
     int h=f-1-k;
     auto u=rect(xx[k],yy[j],xx[k+1],yy[j+1],0),v=rect(xx[h],yy[j],xx[h+1],yy[j+1],1);
     combine(t+(j*f+k)*d,u,v);
    }
    float wt=color?(f==2?.08f:.04f):(f==4?.46f:f==2?.18f:.14f);
    grp(t,f*f*d,out,scale*sqrtf(wt));out+=d*f*f;
   }
   ring(t,bb,bb.extend(.42f));grp(t,d,out,scale*sqrtf(color?.025f:.075f));
  }
 }
 void image(const vector<float>&r,float*y){
  vector<float> tmp(d*2);
  for(int m=0;m<3;m++){
   int W=m==1?2:1,H=m==0?1:m==1?2:3;
   for(int j=0;j<H;j++)for(int i=0;i<W;i++){
    fill(tmp.begin(),tmp.end(),0.f);
    for(int b=j*6/H;b<(j+1)*6/H;b++)for(int x=i*2/W;x<(i+1)*2/W;x++){
     const float *p=r.data()+(b*2+x)*2*d,*q=r.data()+(b*2+(1-x))*2*d+d;
     for(int k=0;k<d;k++){tmp[k]+=p[k];tmp[k+d]+=q[k];}
    }
    for(int k=0;k<d;k++)y[k]=power(tmp[k])+flip[k]*power(tmp[k+d]);
    y+=d;
   }
  }
 }
};
extern "C" void extract(int W,int H,const byteu*lab,Box*b,int n,const float*p1,const float*p2,const float*p3,const float*p4,int mode,byteu*y,float*im,float scale){
 Dense a(W,H,lab,mode);
 if(y){
  Pool s(a,p1),c(a,p2);int stride=s.d*22+c.d*6;
  vector<float> r;s.g.encode(a,false,0,r);s.local(r,b,n,stride,0,y,scale);
  r.clear();c.g.encode(a,false,0,r);c.local(r,b,n,stride,0,y+s.d*22,scale);
 }
 if(im){
  Pool s(a,p3),c(a,p4);
  vector<float> r;s.g.encode(a,true,0,r);s.image(r,im);
  r.clear();c.g.encode(a,true,0,r);c.image(r,im+8*s.d);
 }
}
}
