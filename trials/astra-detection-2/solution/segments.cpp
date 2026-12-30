#include "util.h"
namespace segments {
// Oversegmentation at two thresholds. Within-group variation + small-region cost
struct Edge {int a,b;};
struct Comp {
 int left=0,top=0,right=0,bottom=0;int num=0;
 int inner=0,core=0;
};
struct Layer {
 int w,h;
 vector<vector<Edge>> edges;
 Layer(int w,int h,const unsigned char *im):w(w),h(h),edges(1024){
  auto add=[&](int i,int j){
   int a=int(im[3*i])-im[3*j],b=int(im[3*i+1])-im[3*j+1],c=int(im[3*i+2])-im[3*j+2];
   int e=min(1023,int(5*sqrtf(a*a+2*b*b+2*c*c)));
   edges[e].push_back({i,j});
  };
  EACH(y,h)EACH(x,w){int i=y*w+x;
    if(x)add(i,i-1);
    if(y){add(i,i-w);if(x)add(i,i-w-1);if(x<w-1)add(i,i-w+1);}
  }
 }
 vector<int> lab;
 vector<Comp> comp;
 void segment(float scale,int minsize){
   int n=w*h;vector<int> p(n),num(n,1);iota(p.begin(),p.end(),0);vector<float> cost(n,scale);
   auto find=[&](int x){while(p[x]!=x){p[x]=p[p[x]];x=p[x];}return x;};
   EACH(t,2)EACH(e,1024){
     for(auto v:edges[e]){
       int x=find(v.a),y=find(v.b);if(x==y)continue;
       if(t==0?(e>min(cost[x],cost[y])):min(num[x],num[y])>=minsize)continue;
       if(num[x]<num[y])swap(x,y);
       p[y]=x;num[x]+=num[y];cost[x]=e+scale/num[x];
     }
   }
   vector<int> k(n,-1);int nc=0;
   lab.resize(n);EACH(i,n){int j=find(i);if(k[j]==-1)k[j]=nc++;lab[i]=k[j];}
   comp.assign(nc,{w,h,0,0});
   EACH(y,h)EACH(x,w){auto &c=comp[lab[y*w+x]];c.num++;c.left=min(c.left,x);c.right=max(c.right,x+1);c.top=min(c.top,y);c.bottom=max(c.bottom,y+1);}
 }
 void stats(Box b,float *out){
    int x=max(0,min(w-1,int(b.x+.5f))),y=max(0,min(h-1,int(b.y+.5f)));
    int r=min(w,max(x+1,int(b.u+.5f))),bot=min(h,max(y+1,int(b.v+.5f)));
    int dx=(r-x)*21/100,dy=(bot-y)*21/100;
    float area=(r-x)*(bot-y);
    float core=(r-x-2*dx)*(bot-y-2*dy);
    int n=0;int ids[1280];
    auto inc=[&](int c,int z,int t){auto &a=comp[c];if(!a.inner && n<1280)ids[n++]=c;a.inner+=z;a.core+=t;};
    for(int j=y;j<bot;++j){
     auto p=lab.data()+w*j;int t=(j>=y+dy && j<bot-dy);
     for(int i=x;i<r;){int k=i++,l=p[k];while(i<r && p[i]==l)i++;
        inc(l,i-k,t*max(0,min(i,r-dx)-max(k,x+dx)));
     }
    }
    float stab=0,fg=0,fg1=0,best=0,dc=0,big=0,cnt=0,co=0,dip=0;
    Box bb={b.u,b.v,b.x,b.y};
    EACH(i,n){auto &a=comp[ids[i]];
      int k=a.inner;float v=float(k)/a.num;
      stab+=k*v;dc+=a.core*v;
      fg+=min(k,a.num-k);
      fg1+=k*(v>.8f);cnt+=v;
      Box t{float(a.left),float(a.top),float(a.right),float(a.bottom)};
      best=max(best,t.iou(b));
      big=max(big,v*k);co=max(co,float(k));
      if(v>.66f){bb.x=min(bb.x,t.x);bb.y=min(bb.y,t.y);bb.u=max(bb.u,t.u);bb.v=max(bb.v,t.v);}
      dip+=v*v*sq(k/area);
      a.inner=a.core=0;
    }
    out[0]=stab/area;out[1]=dc/core;out[2]=fg/area;out[3]=fg1/area;
    out[4]=cnt;out[5]=n;out[6]=best;out[7]=big/area;out[8]=co/area;out[9]=dip;
    out[10]=bb.u>bb.x?b.iou(bb):0;out[11]=dc/core-stab/area;
 }
};
}
extern "C" void segments_stats(int w,int h,unsigned char *im,int n,Box *b,float *out){
 segments::Layer m(w,h,im);
 m.segment(430,51);EACH(j,n)m.stats(b[j],out+24*j);
 m.segment(1450,84);EACH(j,n)m.stats(b[j],out+24*j+12);
}
