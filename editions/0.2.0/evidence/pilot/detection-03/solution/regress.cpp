#include "base.h"
// regress the four sides, sharing statistics across classes
namespace reg {
struct Label {float c;Box b;float diff,t,p;};
extern "C" void locfeat(int n,const float*X,const float*D,int top,int nf,int dn,int train,const int*ix,float*out){
 for(int h=0;h<n;h++,out+=dn){
  int q=ix[h],base=q-q%top;
  const float *x=X+long(q)*nf;
  const Box &b=*(Box*)(D+8*q);
  float*a=out;
  *a++=x[0];*a++=x[2];*a++=x[3];*a++=x[4];*a++=x[5];*a++=x[6];*a++=x[7];
  for(int k=19;k<56;k++)*a++=x[k];
  for(int k=89;k<95;k++)*a++=x[k];
  for(int m=0;m<4;m++){
   float mass=0,p[4]={},v[4]={},best=-1e8f,c[4]={},ov=0;
   for(int j=base;j<base+top;j++){
    if(j==q||D[j*8+7]<0)continue;
    const Box &s=*(Box*)(D+8*j);float t=s.iou(b);
    if(t<.18f)continue;
    const float*z=X+long(j)*nf;
    float score=m==0?1.8f*(z[0]-x[0]):m==1?1.55f*(z[2]-x[2]):m==2?1.7f*(z[6]-x[6]):.25f*(z[0]-x[0])+logf((.5f+z[40])/(.5f+x[40]));
    float wt=expf(clamp(score,-8.f,8.f))*t;
    float d[4]={(s.x-b.x)/b.w(),(s.y-b.y)/b.h(),(s.X-b.X)/b.w(),(s.Y-b.Y)/b.h()};
    for(int k=0;k<4;k++){p[k]+=wt*d[k];v[k]+=wt*d[k]*d[k];}
    if(score>best){best=score;copy(d,d+4,c);}
    mass+=wt;ov+=wt*t;
   }
   float inv=1.f/(mass+.00001f);
   *a++=logf(mass+.001f);*a++=ov*inv;*a++=best;
   for(int k=0;k<4;k++)*a++=p[k]*inv;
   for(int k=0;k<4;k++)*a++=sqrtf(max(0.f,v[k]*inv-sqr(p[k]*inv)));
   for(int k=0;k<4;k++)*a++=c[k];
  }
  float src[4]={x[36],x[37],x[38],x[39]};
  *a++=x[34];
  *a++=x[35];
  fill(a,out+dn,0.f);
  if(a>out+dn)abort();
 }
}
}
