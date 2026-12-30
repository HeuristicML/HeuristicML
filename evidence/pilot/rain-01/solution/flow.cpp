#include <cmath>
#include <cstdint>
#include <algorithm>
#include <vector>
#include <array>
using namespace std;
namespace mf {
constexpr int N = 384, D = N/2, W = N/8, U=W*W, NS=3;
using u8=unsigned char;
using Img = float[D][D];
struct Flow {float x,y,r;};
struct Prefix {
 double p[D+1][D+1];
 void calc(Img& a, bool square){
  fill(p[0],p[0]+D+1,0.);
  for(int i=1;i<=D;i++){
    double s=p[i][0]=0;
    for(int j=1;j<=D;j++){
     double q=a[i-1][j-1]; s+=square?q*q:q; p[i][j]=p[i-1][j]+s;
    }
  }
 }
 // sum over x0..x1 and y0..y1
 double get(int x0,int y0,int x1,int y1) const {
  return (p[y1][x1]-p[y0][x1])-(p[y1][x0]-p[y0][x0]);
 }
};
struct Frame {
 Img a;
 Prefix p,q;
 void init(const u8 *x, float power=1.f,float cut=0.f){
  float lut[256];for(int i=0;i<256;i++)lut[i]=pow(max(i-cut,0.f)*.01f,power)*25.f;
  for(int i=0;i<D;i++) for(int j=0;j<D;j++){
    auto p=x+i*2*N+2*j;
    a[i][j]=lut[p[0]]+lut[p[1]]+lut[p[N]]+lut[p[N+1]];
  }
  p.calc(a,false);q.calc(a,true);
 }
};
// local displacement scores at 3 spatial scales. dx,dy positive when moving right/down
void correlate(const Frame& A,const Frame& B,int dx,int dy,float* out){
 // sum ab (only need at window boundaries 0 mod 4)
 int x0=max(0,dx),x1=min(D,D+dx),y0=max(0,dy),y1=min(D,D+dy);
 float tmp[D][D]={};
 for(int y=y0;y<y1;y++)for(int x=x0;x<x1;x++)tmp[y][x]=A.a[y][x]*B.a[y-dy][x-dx];
 double P[W+1][W+1];fill(P[0],P[0]+W+1,0.);
 for(int i=0;i<W;i++){
   double s=P[i+1][0]=0;
   for(int j=0;j<W;j++){
     float v=0; for(int t=0;t<4;t++)for(int k=0;k<4;k++)v+=tmp[i*4+t][j*4+k];
     s+=v; P[i+1][j+1]=s+P[i][j+1];
   }
 }
 for(int l=0,r=1;l<NS;l++,r=2*r+1){
  for(int i=0;i<W;i++){
   int i0=max(0,i-r),i1=min(W,i+r+1),a=max(i0*4,y0),b=min(i1*4,y1);
   for(int j=0;j<W;j++){
    int j0=max(0,j-r),j1=min(W,j+r+1),c=max(j0*4,x0),d=min(j1*4,x1);
    int n=(b-a)*(d-c);
    float val=0;
    if(b>a&&d>c&&n>=24){
     double ab=(P[i1][j1]-P[i0][j1])-(P[i1][j0]-P[i0][j0]);
     double aa=A.q.get(c,a,d,b),bb=B.q.get(c-dx,a-dy,d-dx,b-dy);
     double sa=A.p.get(c,a,d,b),sb=B.p.get(c-dx,a-dy,d-dx,b-dy);
     double m=sa*sb/n;
     val=2*(ab-m)/(aa+bb-2*m+25*n);
     if(n<(i1-i0)*(j1-j0)*11)val*=float(n)/((i1-i0)*(j1-j0)*11);
    }
    out[l*U+i*W+j]=val;
   }
  }
 }
}
struct Volume {
 int R,L; float step;
 vector<float> data;
 void set(int _R,float _step){R=_R;L=2*R+1; step=_step; data.resize(L*L*NS*U);}
 float* cell(int x,int y){return data.data()+((y+R)*L+(x+R))*NS*U;}
 void compute(const Frame& A,const Frame& B, int lag,int mult,float maxSpeed){
   set(int(ceil(maxSpeed*lag/(2*mult))),float(mult*2)/lag);
   for(int y=-R;y<=R;y++)for(int x=-R;x<=R;x++)correlate(A,B,x*mult,y*mult,cell(x,y));
 }
 void add(Volume& b,float strength){
   for(int y=-R;y<=R;y++)for(int x=-R;x<=R;x++){
     float u=x*step/b.step,v=y*step/b.step;
     int i=clamp(int(floor(u)),-b.R,b.R-1),j=clamp(int(floor(v)),-b.R,b.R-1);
     float dx=clamp(u-i,0.f,1.f),dy=clamp(v-j,0.f,1.f);
     auto a=cell(x,y);
     auto p=b.cell(i,j),q=b.cell(i+1,j),r=b.cell(i,j+1),s=b.cell(i+1,j+1);
     for(int k=0;k<NS*U;k++) a[k]+=strength*((p[k]*(1-dx)+q[k]*dx)*(1-dy)+(r[k]*(1-dx)+s[k]*dx)*dy);
   }
 }
 void solve(Flow* F,const float* penalties){
   Flow prior[U]={};
   float peak[U],z[9][U];int px[U],py[U];
   for(int l=NS-1;l>=0;l--){
    auto out=F+l*U;
    float reg=penalties[l];
    fill(peak,peak+U,-1000.f);
    for(int y=-R;y<=R;y++)for(int x=-R;x<=R;x++){
      float* v=cell(x,y)+l*U;
      for(int k=0;k<U;k++){
       float dx=step*x-prior[k].x,dy=step*y-prior[k].y;
       float value=v[k]-reg*(dx*dx+dy*dy);
       if(value>peak[k])peak[k]=value,px[k]=x,py[k]=y;
      }
    }
    for(int k=0;k<U;k++){
     int x=px[k],y=py[k];
     for(int j=-1;j<=1;j++)for(int i=-1;i<=1;i++){
       float dx=step*(x+i)-prior[k].x,dy=step*(y+j)-prior[k].y;
       z[4+3*j+i][k]=cell(clamp(x+i,-R,R),clamp(y+j,-R,R))[l*U+k]-reg*(dx*dx+dy*dy);
     }
     float curvX=2*z[4][k]-z[3][k]-z[5][k]+.0001f,curvY=2*z[4][k]-z[1][k]-z[7][k]+.0001f;
     float gradX=.5f*(z[5][k]-z[3][k]),gradY=.5f*(z[7][k]-z[1][k]);
     float cross=-.25f*(z[0][k]+z[8][k]-z[2][k]-z[6][k]);
     float sc=1.f/max(.5f*curvX*curvY,curvX*curvY-cross*cross);
     float u=clamp((gradX*curvY-gradY*cross)*sc,-.65f,.65f),v=clamp((gradY*curvX-gradX*cross)*sc,-.65f,.65f);
     out[k]={(x+u)*step,(y+v)*step,cell(x,y)[l*U+k]};
    }
    if(l>0){
     int r=l==2?3:1;
     for(int i=0;i<W;i++)for(int j=0;j<W;j++){
       float sx=0,sy=0,ss=1e-6f;
       for(int y=max(0,i-r);y<=min(W-1,i+r);y++)for(int x=max(0,j-r);x<=min(W-1,j+r);x++){
        Flow a=out[y*W+x];float w=.05f+max(a.r,0.f);sx+=a.x*w;sy+=a.y*w;ss+=w;
       }
       prior[i*W+j]={sx/ss,sy/ss,0};
     }
    }
   }
 }
};
}
using namespace mf;
extern "C" void flow(const u8* video,Flow* F, int n, int *lags,int *mults,float *weights,float *penalties,float power,float cut,int individual,float maxSpeed){
 Frame a,b; a.init(video,power,cut);
 Volume v,sum;
 for(int j=0;j<n;j++){
  b.init(video-N*N*lags[j],power,cut);
  v.compute(a,b,lags[j],mults[j],maxSpeed);
  if(individual)v.solve(F+(j+1)*NS*U,penalties);
  if(n>1){
    if(j==0)sum.set(int(maxSpeed*2),.5f);
    sum.add(v,weights[j]);v.data.clear();v.data.shrink_to_fit();
  }
 }
 (n>1?sum:v).solve(F,penalties);
}
