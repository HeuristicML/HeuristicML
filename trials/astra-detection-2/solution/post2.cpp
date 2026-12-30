#include "util.h"
namespace refine {
struct Res:Box { float s,c; };
struct Params {
 float t,v,delta,sw,alpha,high,drop,boost,cross,sm,other;
};
inline float logistic(float x){return 1/(1+expf(-x));}
struct Hyp:Box {
 float prob,s,a;
};
}
extern "C" int post2(int n,const Det *b,const int *ij,const float *score,const refine::Params *param,int keep,float low,refine::Res *out){
 using namespace refine;
 Params p=*param;
 vector<Hyp> q[20];int m=0;
 EACH(i,n)if(score[i]>=low) q[ij[2*i+1]].push_back({b[ij[2*i]],score[i],logf(score[i]),1});
 EACH(c,20){
  auto &d=q[c];
  // pool scores of neighbors
  for(auto &y:d){
   float other=0,w=0,total=0;
   for(auto &x:d)if(&x!=&y){
     float o=x.iou(y);
     if(o>.2f){
      float a=expf((o-.5f)*5.f);
      other=max(other,x.prob*a);w+=a;total+=a*x.prob;
     }
   }
   y.s+=p.boost*logf(1+total*.7f+other*.3f);
   y.s+=p.sm*logf((y.prob+total)/(y.prob*(w+1)));
  }
  EACH(k,keep){
   auto it=max_element(d.begin(),d.end(),[](auto x,auto y){return x.s<y.s;});
   if(it==d.end() || it->s<logf(low))break;
   // coordinate refinement
   auto &y=*it; Box s=y;
   if(p.v>0){
    Box z{0,0,0,0};float sw=0;
    for(auto &a:d){
      float ov=s.iou(a);if(ov<p.delta || a.a<.02f)continue;
      float t=expf((logf(a.prob)-logf(y.prob))/p.v)*powf(ov,p.sw)*a.a;
      sw+=t;z.x+=t*a.x;z.y+=t*a.y;z.u+=t*a.u;z.v+=t*a.v;
    }
    if(sw>0)s=z.scale(1/sw,1/sw);
   }
   out[m++]={s,y.s,float(c)};
   // suppress duplicates
   for(auto &a:d){
    float ov=a.iou(s);
    if(&a==&y || ov>p.high){a.s=-1000;a.a=0;continue;}
    float z=p.alpha * sq(pos(ov-p.t))+p.drop;
    a.s-=z; a.a*=expf(-z);
   }
  }
 }
 // adjusting confidence for competing classes
 vector<float> val(m);
 EACH(i,m){
   float a=0,u=0;
   EACH(j,m)if(i!=j){
     float v=expf(out[j].s);
     if(out[i].c!=out[j].c)a=max(a,v*min(1.f,out[i].iou(out[j])*1.5f));
     else u=max(u,v);
   }
   val[i]=out[i].s-p.cross*a+p.other*u;
 }
 EACH(i,m)out[i].s=val[i];
 return m;
}
