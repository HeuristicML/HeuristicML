#include "util.h"
// Edge-group based proposals
namespace proposal {
struct Pt {
 float dx=0,dy=0, mag=0, wt=0;
 int id=0;
};
struct Segment {
 float x=0,y=0, dx=0,dy=0, wt=0;
 vector<pair<int,float>> nbr;
};
struct EdgeIntegral {float m=0,n=0;};
struct Range { int lo,hi; };
struct SegArray {
 vector<int> ids,idx;
 // index all contours intersecting each row
 void make(int w,int h,const vector<Pt> &p,int a,int b){
   idx.resize((w+1)*h);
   EACH(j,h){
    int prev=0;
    EACH(i,w){
     int id=p[a*i+b*j].id;
     if(id>0 && id!=prev)ids.push_back(id);
     prev=id;
     idx[j*(w+1)+i]=ids.size()-(id>0);
    }
    idx[j*(w+1)+w]=ids.size();
   }
 }
};
struct Edge {
 int W,H;
 vector<Pt> p;
 vector<Segment> seg;
 vector<EdgeIntegral> ii;
 SegArray horiz,vert;
 vector<int> alive;
 vector<float> f;
 vector<int> ord;
 vector<float> norm;
 int stamp=0;
 void init(int w,int h,const unsigned char *im,float k){
  W=w;H=h;p.resize(w*h);
  // color derivative magnitude and direction
  for(int y=1;y<h-1;y++)for(int x=1,i=y*w+1;x<w-1;x++,i++){
   Pt &z=p[i];
   EACH(c,3){
    auto *q=im+3*i+c;
    float dx=float(q[3])-q[-3],dy=float(q[3*w])-q[-3*w];
    float m=(sq(dx)+sq(dy))*(c==0?1.f:1.75f);
    if(m>z.mag){z.mag=m;z.dx=dx;z.dy=dy;}
   }
   z.mag=sqrtf(z.mag);
   if(z.mag>0){float t=1/sqrtf(sq(z.dx)+sq(z.dy)); z.dx*=t;z.dy*=t;}
  }
  vector<float> sm((w+1)*(h+1));
  EACH(y,h){float a=0;EACH(x,w){int j=(y+1)*(w+1)+x+1;a+=p[y*w+x].mag;sm[j]=a+sm[j-w-1];}}
  vector<int> pts;
  for(int y=1;y<h-1;y++)for(int x=1,i=y*w+1;x<w-1;x++,i++){
   Pt &z=p[i]; if(z.mag<6)continue;
   int u=abs(z.dx)>abs(z.dy)?1:w;
   int v=(w+1-u)*(z.dx*z.dy<0?-1:1);
   float r=min(abs(z.dx),abs(z.dy))/max(abs(z.dx),abs(z.dy));
   if((1-r)*p[i+u].mag+r*p[i+u+v].mag>z.mag || (1-r)*p[i-u].mag+r*p[i-u-v].mag>=z.mag)continue;
   int xmin=max(0,x-6),xmax=min(w,x+7),a=max(0,y-6),b=min(h,y+7);
   float avg=(sm[b*(w+1)+xmax]+sm[a*(w+1)+xmin]-sm[b*(w+1)+xmin]-sm[a*(w+1)+xmax])/((xmax-xmin)*(b-a));
   z.wt=min(1.f,z.mag/(37.f+1.6f*avg));
   if(z.wt>.15f) pts.push_back(i); else z.wt=0;
  }
  // link smooth, continuous contours
  sort(pts.begin(),pts.end(),[&](int i,int j){return p[i].wt>p[j].wt;});
  seg.emplace_back();
  vector<int> cur;
  for(int i:pts)if(!p[i].id){
   float dx=p[i].dx,dy=p[i].dy;
   int n=seg.size(); int reps[2];
   cur.clear();cur.push_back(i);p[i].id=n;
   Segment s;
   s.dx=dx*p[i].wt; s.dy=dy*p[i].wt;s.wt=p[i].wt;
   EACH(b,2){
    int j=i;
    float sg=b?-1.f:1.f;
    while(true){
     reps[b]=j;
     Pt &t=p[j];float best=.25f;int id=-1;
     for(int yy=-1;yy<=1;++yy)for(int xx=-1;xx<=1;++xx){
      Pt &r=p[j+yy*w+xx];
      if(r.wt<=0 || r.id)continue;
      float a=t.dx*r.dx+t.dy*r.dy;
      float d=sg*(t.dx*yy-t.dy*xx);
      float v=sq(a)*d*(xx*yy?.707f:1.f)*abs(r.dx*dx+r.dy*dy)*min(1.f,r.wt*2+.5f);
      if(v>best){best=v;id=j+yy*w+xx;}
     }
     if(id<0)break;
     Pt &u=p[id];
     if(u.dx*t.dx+u.dy*t.dy<0){u.dx=-u.dx;u.dy=-u.dy;}
     j=id;cur.push_back(j);u.id=n;
     s.dx+=u.dx*u.wt;s.dy+=u.dy*u.wt;s.wt+=u.wt;
    }
   }
   if(s.wt<1.1f || cur.size()==1){for(int j:cur)p[j].id=-1; continue;}
   int rep=i;float goal=(reps[0]%w+reps[1]%w)*.5f,goy=(reps[0]/w+reps[1]/w)*.5f,dist=w*w+h*h;
   for(int j:cur){float d=sq(j%w-goal)+sq(j/w-goy);if(d<dist){dist=d;rep=j;}}
   s.x=rep%w;s.y=rep/w;float scale=1/sqrtf(1e-8f+sq(s.dx)+sq(s.dy));s.dx*=scale;s.dy*=scale;
   seg.push_back(s);
  }
  // affinities between groups
  for(int i:pts){
   int a=p[i].id;if(a<0){p[i].id=0;continue;}
   int x=i%w,y=i/w;
   if(min(min(x,y),min(w-x-1,h-y-1))<2)continue;
   for(int yy=-2;yy<=0;yy++) for(int xx=-2;xx<= (yy==0?-1:2);xx++){
    int b=p[i+yy*w+xx].id;
    if(b<=0 || b==a)continue;
    Segment &s=seg[a],&t=seg[b];
    float dx=s.x-t.x,dy=s.y-t.y;
    float sim=(s.dx*dy-s.dy*dx)*(t.dx*dy-t.dy*dx)/(dx*dx+dy*dy);
    float score=sq(sim);
    if(score<.10f)continue;
    bool hit=false;for(auto pair:s.nbr)if(pair.first==b){hit=true;break;}
    if(!hit){s.nbr.emplace_back(b,score);t.nbr.emplace_back(a,score);}
   }
  }
  int N=seg.size(),L=w+1;
  ii.resize(L*(h+1));
  for(int i=1;i<N;i++)ii[(int(seg[i].y)+1)*L+int(seg[i].x)+1].m+=seg[i].wt;
  EACH(y,h){float a=0,b=0;EACH(x,w){int j=(y+1)*L+x+1;Pt &e=p[y*w+x];a+=ii[j].m;b+=e.id>0?e.wt:0;ii[j].m=a+ii[j-L].m;ii[j].n=b+ii[j-L].n;}}
  horiz.make(w,h,p,1,w);vert.make(h,w,p,w,1);
  alive.resize(N);f.resize(N);ord.resize(4*N);
  for(int i=0;i<=w+h;i++)norm.push_back(powf(200.f/max(i,1),k)/200.f);
 }
 inline void get(const SegArray &v,int y,int x,int u,int &n){
   int end=v.idx[y+u];
   for(int k=v.idx[y+x];k<end;++k){int id=v.ids[k];if(alive[id]!=stamp){alive[id]=stamp;f[id]=1;ord[n++]=id;}}
 }
 inline float upper(int x,int y,int u,int v){
  int l=W+1,a=y*l,b=v*l;
  float m=ii[b+u].m-ii[b+x].m+ii[a+x].m-ii[a+u].m;
  int dx=(u-x)/4,dy=(v-y)/4;x+=dx;u-=dx;a+=dy*l;b-=dy*l;
  return m-.9f*(ii[b+u].n-ii[b+x].n+ii[a+x].n-ii[a+u].n);
 }
 inline float score(int x,int y,int u,int v,float low,int deep){
   x=max(0,x);u=min(W,u);y=max(0,y);v=min(H,v);
   int w=u-x,h=v-y;
   if(min(w,h)<10)return -1;
   float g=norm[w+h],m=upper(x,y,u,v);
   if(m*g<=low)return -1;
   stamp++;int n=0;
   get(horiz,y*(W+1),x,u,n); get(horiz,(v-1)*(W+1),x,u,n);
   get(vert,x*(H+1),y,v,n); get(vert,(u-1)*(H+1),y,v,n);
   if(deep)for(int i=0;i<n;i++){
    int a=ord[i];float val=f[a];
    for(auto pair:seg[a].nbr){
     int b=pair.first;float t=val*pair.second;
     if(t<.08f || (alive[b]==stamp && t<=f[b]))continue;
     auto &s=seg[b];if(s.x<x || s.x>=u || s.y<y || s.y>=v)continue;
     if(alive[b]!=stamp) {alive[b]=stamp;ord[n++]=b;}
     f[b]=t;
    }
   }
   EACH(i,n){int j=ord[i];auto &s=seg[j];if(s.x>=x && s.x<u && s.y>=y && s.y<v)m-=f[j]*s.wt;}
   return m*g;
 }
 void refine(Det &r,int deep){
   int x=r.x,y=r.y,u=r.u,v=r.v;
   float b=score(x,y,u,v,-1,deep);
   for(int dx=max(1,int((u-x)*.086f)),dy=max(1,int((v-y)*.086f));max(dx,dy)>1;dx/=2,dy/=2){
    int a=x,c=y,d=u,e=v;
    float t;
    #define MOVE(q,h,l,r) if(h){int save=q,where=save; q=max(l,save-h);t=score(a,c,d,e,b,deep);if(t>b){b=t;where=q;} q=min(r,save+h);t=score(a,c,d,e,b,deep);if(t>b){b=t;where=q;} q=where;}
    MOVE(c,dy,0,e-1);MOVE(e,dy,c+1,H);MOVE(a,dx,0,d-1);MOVE(d,dx,a+1,W);
    #undef MOVE
    x=a;y=c;u=d;v=e;
   }
   r={float(x),float(y),float(u),float(v),b};
 }
 static void nms(vector<Det>&d,float t,int keep){
   sort(d.begin(),d.end(),[](auto &a,auto &b){return a.s>b.s;});
   int n=0;
   vector<int> bins[96];
   float step=-1/logf(t);
   for(auto r:d){
    float area=r.a();int k=min(94,1+(int)(logf(area*.001f+1)*step));
    bool bad=false;
    for(int j=k-1;j<=k+1 && !bad;j++)for(int i:bins[j])if(d[i].iou(r)>t){bad=true;break;}
    if(bad)continue;
    bins[k].push_back(n);d[n++]=r;
    if(n>=keep)break;
   }
   d.resize(n);
 }
 vector<Det> detect(int K,float st,float t){
   vector<Det> d;
   for(float wf=14;wf<=W*1.14;wf*=1+st){int w=min(W,int(wf+.5f));
    for(float hf=14;hf<=H*1.14;hf*=1+st){int h=min(H,int(hf+.5f));
     if(w*h<630 || w>h*4.3f || h>w*4.3f)continue;
     int nx=max(1,1+(int)roundf((W-w)/(w*st*.72f))),ny=max(1,1+(int)roundf((H-h)/(h*st*.72f)));
     float dx=(W-w)/float(max(1,nx-1)),dy=(H-h)/float(max(1,ny-1));
     EACH(iy,ny) {int y=int(dy*iy+.5f);EACH(ix,nx){int x=int(dx*ix+.5f);
      float s=score(x,y,x+w,y+h,.017f,0);
      if(s>.017f)d.push_back({float(x),float(y),float(x+w),float(y+h),s});
     }}
    }
   }
   nms(d,.736f,int(K*2.7f));
   for(auto &r:d){refine(r,0);r.s=score(r.x,r.y,r.u,r.v,0,1);}
   nms(d,t,K);
   return d;
 }
};
}
extern "C" int edges(int w,int h,unsigned char*im,int K,float k,float st,float t,Det*out){
 proposal::Edge e;e.init(w,h,im,k);auto d=e.detect(K,st,t);copy(d.begin(),d.end(),out);return d.size();
}
namespace proposal {
// Contrast features comparing inside region, center core and surround
struct Stats {
 float n=0;
 float gr=0,e=0,mag2=0;
 float hist[200]={};
 void add(int k,float m,float s){hist[k]++;n++;gr+=m;e+=s;mag2+=m*m;}
 float chi(const Stats &q) const {
   float a=0;EACH(i,200)a+=min(hist[i]/max(n,1.f),q.hist[i]/max(q.n,1.f));return 1-a;
 }
};
int describe(Edge &edge, const unsigned char *lab, int n, Det *d, float *out, int stride){
 int w=edge.W,h=edge.H;
 auto &ii=edge.ii;
 auto round_=[](float x){return int(x+.5f);};
 int dim=0;
 EACH(j,n){
  float *p=out+j*stride;
  Det &b=d[j];
  auto mean=[&](Box a){
    int x=round_(a.x),y=round_(a.y),u=round_(a.u),v=round_(a.v);
    float s=ii[(w+1)*y+x].n+ii[(w+1)*v+u].n-ii[(w+1)*v+x].n-ii[(w+1)*y+u].n;
    return s/max(1,(v-y)*(u-x));
  };
  int l=round_(b.x),r=round_(b.u),t=round_(b.y),f=round_(b.v);
  b.s=edge.score(l,t,r,f,-1,1);
  *p++=b.s;
  float base=mean(b);
  float core=mean(b.extend(-.18f,w,h));
  *p++=base;*p++=core;
  *p++=b.s/(.02f+base);*p++=core/(.02f+base);
  *p++=b.s/(.04f+edge.upper(l,t,r,f)*edge.norm[r-l+f-t]);
  EACH(i,2){
   auto outer=b.extend(i?.32f:.12f,w,h);
   float ring=(mean(outer)*outer.a()-base*b.a())/(outer.a()-b.a()+1);
   *p++=ring;*p++=base/(.025f+ring);*p++=(base-ring);
  }
  float top=mean({b.x,b.y,b.u,b.y+b.h()*.15f});
  float bot=mean({b.x,b.v-b.h()*.15f,b.u,b.v});
  float left=mean({b.x,b.y,b.x+b.w()*.15f,b.v});
  float right=mean({b.u-b.w()*.15f,b.y,b.u,b.v});
  *p++=(left+right+top+bot)*.25f;
  *p++=min(min(left,right),min(top,bot));
  *p++=max(max(left,right),max(top,bot));
  // Color and contrast
  Stats all,inside,outside,center;
  for(int y=-6;y<22;y++){
   int v=int(b.y+(y+.5f)*b.h()/16);if(v<0 || v>=h)continue;
   for(int x=-6;x<22;x++){
    int u=int(b.x+(x+.5f)*b.w()/16);if(u<0 || u>=w)continue;
    int i=v*w+u;const auto *q=lab+3*i;
    int k=(q[0]>>5)*25+5*min(max((int(q[1])-91)/15,0),4)+min(max((int(q[2])-91)/15,0),4);
    float m=edge.p[i].mag, s=edge.p[i].wt;
    int side=min(min(x,15-x),min(y,15-y));
    if(side>=0)inside.add(k,m,s);else outside.add(k,m,s);
    if(side>=3)center.add(k,m,s);
   }
  }
  float a=inside.gr/max(1.f,inside.n),z=outside.gr/max(1.f,outside.n);
  float b1=inside.mag2/max(1.f,inside.n),b2=outside.mag2/max(1.f,outside.n);
  *p++=inside.chi(outside);*p++=center.chi(outside);*p++=center.chi(inside);
  *p++=a;*p++=z;*p++=a/(z+3.f);
  *p++=b1;*p++=b1/(100+b2);*p++=b1/(a+3.f);*p++=b1/(a*a+25.f);
  *p++=inside.e/inside.n;
  dim=p-(out+j*stride);
 }
 return dim;
}
}
extern "C" int proposals(int w,int h,unsigned char*im,int K,float k,float st,float t,Det*out,int init,int maxh,const Det *extra,int ne,float*stats,int stride){
 proposal::Edge e;e.init(w,h,im,k);auto d=e.detect(K,st,t);
 int n=init;
 // edge anchors first
 for(auto r:d)out[n++]=r;
 int u=n;
 EACH(i,ne){
  if(n>=u+maxh)break;
  auto &r=extra[i];
  bool okay=true;EACH(j,n)if(r.iou(out[j])>.75f){okay=false;break;}
  if(okay)out[n++]=r;
 }
 proposal::describe(e,im,n,out,stats,stride);
 return n;
}
