#include <cmath>
#include <algorithm>
#include <vector>
using namespace std;
struct Box {float x,y,r,b;
  float area()const{return (r-x)*(b-y);}
  float iou(Box z)const{
    float a=max(0.f,min(r,z.r)-max(x,z.x))*max(0.f,min(b,z.b)-max(y,z.y));return a/(area()+z.area()-a);
  }
};
// Greedy detections. For each peak, let neighboring proposals vote on
// the coordinates, giving a small confidence bonus for corroboration.
// Suppress using both the original and voted box and a mix of IoU and
// containment. Give the unsuppressed boxes a softer overlap penalty.
extern "C" void nms2(int images,int cats,const int* offs,const float* rect,int stride,const float* score,int m,const float* params,float* out){
  float nms=params[0],vote=params[1],temp=params[2],inner=params[3],pen=params[4],gamma=params[5],expand=params[6],offset=params[7],support=params[8],decay=params[9],smooth=params[10],adapt=params[11],size=params[12],stv=params[13];
  #pragma omp parallel for schedule(static)
  for(int i=0;i<images;i++){
    int n=offs[i+1]-offs[i];
    vector<Box>a(n);
    for(int j=0;j<n;j++){
        auto b=rect+(offs[i]+j)*stride;
        a[j]={b[0],b[1],b[2],b[3]};
    }
    vector<float> tmp(n),best(n);
    for(int c=0;c<cats;c++){
      auto scores=score+offs[i]*cats+c;
      for(int j=0;j<n;j++){tmp[j]=scores[j*cats];best[j]=0;}
      auto res=out+((i*cats+c)*m)*5;
      for(int k=0;k<m;k++){
        if(n==0)break;
        int u=max_element(tmp.begin(),tmp.end())-tmp.begin();
        float s=tmp[u];if(s< -1e6f)break;
        Box z=a[u];
        float sum=0,x=0,y=0,r=0,b=0,num=0;
        float adj=clamp(logf(z.area()/24600.f)*.5f,-1.2f,1.f);
        float vt=vote+adapt*adj;
        float tp=temp+stv*adj;
        for(int j=0;j<n;j++){
           float v=a[j].iou(z);
           if(v>=vt-smooth && tmp[j]>-1e6f){
               float rel=v>vt+smooth||smooth==0?1:(.5f+(v-vt)*(.5f/smooth));
               float t=rel*expf((tmp[j]-s)*tp+size*logf(a[j].area()/z.area()));
               sum+=t;x+=a[j].x*t;y+=a[j].y*t;r+=a[j].r*t;b+=a[j].b*t;
               num+=rel;
           }
        }
        x/=sum;y/=sum;r/=sum;b/=sum;
        float w=r-x,h=b-y;
        res[0]=s+support*(logf(sum)-decay*logf(num))-offset*logf(k+1.f);
        res[1]=x-expand*w;res[2]=y-expand*h;res[3]=r+expand*w;res[4]=b+expand*h;res+=5;
        Box avg{x,y,r,b};
        for(int j=0;j<n;j++)if(tmp[j]>-1e6f){
           Box t=a[j];
           float v=t.iou(z),q=t.iou(avg);
           float overlap=max(v,q);
           float ioa=overlap*(1+max(t.area(),z.area())/min(t.area(),z.area()))/(1+overlap);
           float d=overlap+(min(1.f,ioa)-overlap)*inner;
           if(d>=nms||j==u)tmp[j]=-1.e9f;
           else if(d>0&&pen>0){
               float l=pen*powf(d,gamma);
               best[j]=max(best[j],l);
               tmp[j]=scores[j*cats]-best[j];
           }
        }
      }
    }
  }
}
