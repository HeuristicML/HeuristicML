// Region proposals: hierarchical grouping of graph-based superpixels
// combined with an edge density sliding box search.
#include <cmath>
#include <vector>
#include <algorithm>
#include <numeric>
#include <queue>
#include <cstring>
#include <cassert>
using namespace std;
using byte_t=unsigned char;
struct Box {
 int x,y,r,b;
 int w()const{return r-x;}
 int h()const{return b-y;}
 int area()const{return w()*h();}
 Box operator+(Box z)const{return Box{min(x,z.x),min(y,z.y),max(r,z.r),max(b,z.b)};}
};
struct Proposal {
 Box box;
 float size,fill,rank,score;
};
struct E {int a,b;};
struct Superpixels {
    int W,H,sz;
    struct Set {int par,n,limit;};
    vector<Set> a;
    int root(int i){while(a[i].par!=i){a[i].par=a[a[i].par].par;i=a[i].par;}return i;}
    void join(int u,int v,int cost,int k){
        if(a[u].n<a[v].n) swap(u,v);
        a[v].par=u; a[u].n+=a[v].n; a[u].limit=cost+k/a[u].n;
    }
    vector<E> bins[512];
    void add(int i,int j,const byte_t* img){
        int d=0;
        for(int c=0;c<3;c++){
            int v=(int)img[i*3+c]-img[j*3+c];d+=v*v;
        }
        bins[(int)(sqrtf(d)+0.5f)].push_back({i,j});
    }
    vector<int> ids;
    int n=0;
    Superpixels(int w,int h,const byte_t *img,int k,int minsize):W(w),H(h),sz(w*h),a(sz),ids(sz){
        for(int y=0,i=0;y<H;y++) for(int x=0;x<W;x++,i++){
            a[i]={i,1,k};
            if(x) add(i,i-1,img);
            if(y) add(i,i-W,img);
        }
        for(int d=0;d<512;d++)for(auto [u,v]:bins[d]){
            u=root(u);v=root(v);if(u!=v && d<=min(a[u].limit,a[v].limit))join(u,v,d,k);
        }
        for(int d=0;d<512;d++)for(auto [u,v]:bins[d]){
            u=root(u);v=root(v);if(u!=v && min(a[u].n,a[v].n)<minsize)join(u,v,0,0);
        }
        for(int i=0;i<sz;i++) if(a[i].par==i)ids[i]=n++;
        for(int i=0;i<sz;i++) ids[i]=ids[root(i)];
    }
};
struct Reg {
    int count=0;
    Box box{10000,10000,0,0};
    float hist[48]={};
    vector<int> adj;
    bool live=true;
};
struct Link {
 float sim;int u,v;
 bool operator<(Link z)const{return sim<z.sim;}
};
void hierarchy(const Superpixels& sp,const byte_t* img,vector<Proposal>& result,int mode){
  int W=sp.W,H=sp.H,N=sp.n;
  vector<Reg> a(N*2);
  auto edge=[&](int i,int j){if(i!=j){a[i].adj.push_back(j);a[j].adj.push_back(i);}};
  for(int y=0,i=0;y<H;y++) for(int x=0;x<W;x++,i++){
    int j=sp.ids[i]; Reg &r=a[j];
    r.box=r.box+Box{x,y,x+1,y+1}; r.count++;
    for(int c=0;c<3;c++)r.hist[c*16+img[i*3+c]/16]+=1;
    if(x)edge(j,sp.ids[i-1]);
    if(y)edge(j,sp.ids[i-W]);
  }
  priority_queue<Link> q;
  float sizewt=mode?0.6f:1.f,fillwt=mode?1.5f:1.f,colwt=mode?.15f:1.f;
  auto push=[&](int i,int j){
    auto &x=a[i],&y=a[j];Box b=x.box+y.box;
    float s=0;
    for(int c=0;c<48;c++)s+=min(x.hist[c],y.hist[c]);
    float v=s*colwt/3-((sizewt-fillwt)*(x.count+y.count)+fillwt*b.area())/float(W*H);
    q.push({v,i,j});
  };
  auto emit=[&](int i){
     Box b=a[i].box;
     if(b.w()>=10&&b.h()>=10&&b.area()>=320 && max(b.h(),b.w())<5*min(b.h(),b.w()))
        result.push_back({b,a[i].count/float(W*H),a[i].count/float(b.area()),1.f/(2*N-max(N,i)-1+1),0});
  };
  for(int i=0;i<N;i++){
     Reg &r=a[i];
     for(float &f:r.hist)f/=r.count;
     sort(r.adj.begin(),r.adj.end());r.adj.erase(unique(r.adj.begin(),r.adj.end()),r.adj.end());
     for(int j:r.adj)if(j<i)push(i,j);
     if(!mode)emit(i);
  }
  vector<int> seen(N*2,0);
  for(int i=N;!q.empty();){
     auto [s,j,k]=q.top();q.pop();
     Reg &x=a[j],&y=a[k];
     if(!x.live||!y.live)continue;
     Reg &r=a[i];
     x.live=y.live=false;
     r.count=x.count+y.count;r.box=x.box+y.box;
     for(int c=0;c<48;c++)r.hist[c]=(x.hist[c]*x.count+y.hist[c]*y.count)/r.count;
     for(int h:{j,k})for(int l:a[h].adj)if(a[l].live&&seen[l]!=i){
        seen[l]=i;r.adj.push_back(l);a[l].adj.push_back(i);push(i,l);
     }
     emit(i);i++;
  }
}
struct F4 {
 float e,x,y,s;
 F4 operator+(F4 z)const{return {e+z.e,x+z.x,y+z.y,s+z.s};}
 F4 operator-(F4 z)const{return {e-z.e,x-z.x,y-z.y,s-z.s};}
 F4 operator*(float a)const{return {e*a,x*a,y*a,s*a};}
};
struct Edges {
 int W,H;vector<F4> data;
 Edges(int w,int h,const byte_t* lab):W(w),H(h),data((w+1)*(h+1)){
  for(int y=0,i=0;y<h;y++){
    F4 sum{};
    for(int x=0;x<w;x++,i++){
      float dx=0,dy=0;
      if(x>0 && x<w-1 && y>0 && y<h-1){
        const auto *p=lab+i*3;
        for(int c=0;c<3;c++){
           int gx=p[3+c]-p[c-3],gy=p[c+3*w]-p[c-3*w];
           dx+=gx*gx;dy+=gy*gy;
        }
      }
      float g=sqrtf(dx+dy),e=max(0.f,sqrtf(g)-2.8f),f=e/(dx+dy+1);
      sum=sum+F4{e,dx*f,dy*f,max(0.f,g-30)};
      data[(y+1)*(w+1)+x+1]=sum+data[y*(w+1)+x+1];
    }
  }
 }
 F4 rect(int x,int y,int r,int b)const{
    return (data[b*(W+1)+r]-data[y*(W+1)+r])-(data[b*(W+1)+x]-data[y*(W+1)+x]);
 }
 float score(Box a)const{
   int x=a.x,y=a.y,r=a.r,b=a.b,w=a.w(),h=a.h();
   auto E=rect(x,y,r,b);int u=w/6,v=h/6;
   auto C=rect(x+u,y+v,r-u,b-v);
   float cuts=0;
   const int m=2;
   if(x>=m)cuts+=rect(x-m,y,x+m,b).y;
   if(r<=W-m)cuts+=rect(r-m,y,r+m,b).y;
   if(y>=m)cuts+=rect(x,y-m,r,y+m).x;
   if(b<=H-m)cuts+=rect(x,b-m,r,b+m).x;
   float d=w+h;
   return (E.e+0.8f*C.e-(1+0.008f*d)*cuts)/(d*sqrtf(d));
 }
 int features(Proposal p,float *out)const{
    Box a=p.box;
    int x=a.x,y=a.y,r=a.r,b=a.b,w=a.w(),h=a.h();
    float *v=out;
    *v++=x;*v++=y;*v++=r;*v++=b;
    *v++=p.size;*v++=p.fill;*v++=p.rank;
    *v++=w/float(W);*v++=h/float(H);*v++=float(w)/h;*v++=float(w*h)/(W*H);
    *v++=abs(w-h)/float(w+h);
    *v++=min(x,W-r)/float(W);*v++=min(y,H-b)/float(H);*v++=(y+b)/float(H);
    *v++=abs(x+r-W)/float(W);*v++=abs(y+b-H)/float(H);
    *v++=score(a);
    F4 E=rect(x,y,r,b); float e=E.e/(w*h),eps=.04f;
    *v++=e;*v++=E.x/(E.e+2);*v++=E.s/(w*h);*v++=E.s/(E.e+2);
    *v++=E.e/(w+h);
    *v++=e/(eps+data.back().e/(W*H));
    for(int m:{6,3}){
       int u=w/m,d=h/m;
       auto c=rect(x+u,y+d,r-u,b-d);
       float f=c.e/((w-2*u)*(h-2*d));
       *v++=f;*v++=f/(eps+e);
    }
    for(int s:{0,1,2}){
      int u=s==0?2:(s==1?max(3,w/10):max(4,w/4)), d=s==0?2:(s==1?max(3,h/10):max(4,h/4));
      int X=max(0,x-u),Y=max(0,y-d),R=min(W,r+u),B=min(H,b+d);
      F4 outer=rect(X,Y,R,B)-E;
      float oe=outer.e/max(1,(R-X)*(B-Y)-w*h);
      *v++=oe;*v++=oe/(e+eps);*v++=(e+eps)/(oe+eps);
      auto l=rect(x,y,x+u,b)*(1.f/(u*h)),rt=rect(r-u,y,r,b)*(1.f/(u*h)),top=rect(x,y,r,y+d)*(1.f/(w*d)),bot=rect(x,b-d,r,b)*(1.f/(w*d));
      *v++=(l.x+rt.x+top.y+bot.y)/(e+eps);
      *v++=(l.y+rt.y+top.x+bot.x)/(e+eps);
      *v++=min({l.e,rt.e,top.e,bot.e})/(e+eps);
      *v++=max({l.e,rt.e,top.e,bot.e})/(e+eps);
      *v++=(l.e+rt.e)/(top.e+bot.e+eps);
      *v++=min(l.x,rt.x)/(e+eps);*v++=min(top.y,bot.y)/(e+eps);
      if(s==0){
        F4 left=rect(X,y,x+u,b)*(1.f/((x+u-X)*h)),right=rect(r-u,y,R,b)*(1.f/((R-r+u)*h));
        F4 up=rect(x,Y,r,y+d)*(1.f/((y+d-Y)*w)),down=rect(x,b-d,r,B)*(1.f/((B-b+d)*w));
        float cut=(left.y+right.y+up.x+down.x),para=(left.x+right.x+up.y+down.y);
        *v++=cut;*v++=para;*v++=cut/(eps+e);*v++=para/(eps+e);*v++=cut/(eps+para);
        *v++=max({left.y,right.y,up.x,down.x})/(eps+e);
      }
    }
    return v-out;
 }
 void dense(vector<Proposal>& props,int n)const{
    vector<Proposal> a;
    for(int h=17;h<H*1.16;h=int(h*1.37+.5))for(int w=16;w<W*1.16;w=int(w*1.37+.5)){
       if(w>3.9*h||h>3.6*w||h*w<460)continue;
       int nx=int(max(0,W-w)/(w*.238+2)+.75),ny=int(max(0,H-h)/(h*.238+2)+.75);
       for(int iy=0;iy<=ny;iy++)for(int ix=0;ix<=nx;ix++){
          int x=nx?(ix*(W-w)+nx/2)/nx:0,y=ny?(iy*(H-h)+ny/2)/ny:0;
          Box b{x,y,nx?x+w:W,ny?y+h:H};
          a.push_back({b,0,0,0,score(b)});
       }
    }
    n=min(n,int(a.size()));
    auto cmp=[](Proposal a,Proposal b){return a.score>b.score;};
    nth_element(a.begin(),a.begin()+n,a.end(),cmp);
    for(int i=0;i<n;i++){
       auto p=a[i];props.push_back(p);
       if(i%2==1) continue;
       for(float dt:{.12f,.05f}){
          Box b=p.box;int dx=max(1,int(b.w()*dt+.5)),dy=max(1,int(b.h()*dt+.5));
          for(int s:{0,1,2,3}){
             auto check=[&](Box t){float val=score(t);if(val>p.score){p.score=val;p.box=t;}};
             auto [x,y,r,b]=p.box;
             if(s==0){check(Box{max(0,x-dx),y,r,b});check(Box{x+dx,y,r,b});}
             if(s==1){check(Box{x,max(0,y-dy),r,b});check(Box{x,y+dy,r,b});}
             if(s==2){check(Box{x,y,min(W,r+dx),b});check(Box{x,y,r-dx,b});}
             if(s==3){check(Box{x,y,r,min(H,b+dy)});check(Box{x,y,r,b-dy});}
          }
       }
       if(p.score>a[i].score&&min(p.box.w(),p.box.h())>=10) props.push_back(p);
    }
 }
};
extern "C" int propose(int W,int H,const byte_t* lab,const byte_t* rgb,const byte_t* hsv,float* out,int cap,int nf,int variants,int dense){
 vector<Proposal> p;
 if(variants>0){Superpixels sp(W,H,lab,85,38);hierarchy(sp,lab,p,0);hierarchy(sp,lab,p,1);}
 if(variants>1){Superpixels sp(W,H,rgb,190,56);hierarchy(sp,rgb,p,0);hierarchy(sp,rgb,p,1);}
 if(variants>2){Superpixels sp(W,H,hsv,120,50);hierarchy(sp,hsv,p,0);hierarchy(sp,hsv,p,1);}
 if(variants>3){Superpixels sp(W,H,lab,210,115);hierarchy(sp,lab,p,0);}
 Edges e(W,H,lab);
 if(dense)e.dense(p,dense);
 // remove duplicates
 sort(p.begin(),p.end(),[](auto& a,auto& b){int c=memcmp(&a.box,&b.box,sizeof(Box));return c?c<0:a.fill>b.fill;});
 int n=0;
 for(int i=0;i<(int)p.size()&&n<cap;i++){
   if(i&&!memcmp(&p[i].box,&p[i-1].box,sizeof(Box)))continue;
   if(e.features(p[i],out+n*nf)!=nf)abort();
   n++;
 }
 return n;
}
// Diversity selection, decreasing a score for overlap
extern "C" int pick(int n,const float* f,int stride,float* s,int k,int* indices){
 vector<Box> a;
 for(int i=0;i<n;i++)a.push_back({(int)f[i*stride],(int)f[i*stride+1],(int)f[i*stride+2],(int)f[i*stride+3]});
 for(int j=0;j<min(n,k);j++){
   int b=max_element(s,s+n)-s;Box z=a[b]; s[b]=-1.e8f;indices[j]=b;
   for(int i=0;i<n;i++){
     auto r=a[i];
     int inter=max(0,min(r.r,z.r)-max(r.x,z.x))*max(0,min(r.b,z.b)-max(r.y,z.y));
     float v=float(inter)/(r.area()+z.area()-inter);
     float t=max(0.f,v-.38f);s[i]-=t*t*(v<.82f?5.f:30.f);
   }
 }
 return min(n,k);
}
// Finer localization measures evaluated only on a shortlist of candidate
// boxes. Includes segment straddling, color contrast, multi-scale edges.
struct Quality {
    int w,h;
    Superpixels sp;
    vector<int> areas;
    Edges fine,coarse;
    const byte_t *lab;
    Quality(int W,int H,const byte_t* a,const byte_t* b):w(W),h(H),sp(w,h,a,133,65),areas(sp.n),fine(w,h,a),coarse(w,h,b),lab(a){
        for(int i:sp.ids)areas[i]++;
    }
    static float sim(const float *a,const float *b,int n){
        float m=0,s=0,t=0;
        for(int i=0;i<n;i++){s+=a[i];t+=b[i];}
        for(int i=0;i<n;i++)m+=min(a[i]/(s+.1f),b[i]/(t+.1f));
        return m;
    }
    int measure(Box a,float* out)const{
        float *v=out;
        auto [x,y,r,b]=a;int W=r-x,H=b-y;
        float A=W*H;
        *v++=W/float(w);*v++=H/float(h);*v++=A/(w*h);*v++=W/float(H);*v++=max(W,H)/float(min(W,H));
        *v++=min(x,w-r)/float(w);*v++=min(y,h-b)/float(h);*v++=abs((x+r)-w)/float(w);*v++=abs((y+b)-h)/float(h);*v++=float(y+b)/h;
        *v++=(x==0)+(y==0)+(r==w)+(b==h);
        // Compare foreground, center, boundary ring, exterior zones.
        float labhist[5][48]={},color[5][128]={};
        vector<float> regions(sp.n*5,0.f);
        int nx=min(26,W),ny=min(26,H);
        for(int i=-ny/3;i<ny+ny/3;i++){
            int yy=floorf(y+H*(i+.5f)/ny);
            if(yy<0||yy>=h)continue;
            for(int j=-nx/3;j<nx+nx/3;j++){
                int xx=floorf(x+W*(j+.5f)/nx);if(xx<0||xx>=w)continue;
                float q=max(abs((j+.5f)*2/nx-1),abs((i+.5f)*2/ny-1));
                int index=yy*w+xx;
                auto hist=[&](int t){
                    auto l=lab+index*3;
                    for(int k=0;k<3;k++)labhist[t][k*16+clamp(8+((int(l[k])-128)/(k?6:16)),0,15)]++;
                    int ci=(l[0]/32)*16+clamp(2+(int(l[1])-128)/12,0,3)*4+clamp(2+(int(l[2])-128)/12,0,3);
                    color[t][ci]++;regions[t*sp.n+sp.ids[index]]++;
                };
                hist(q<1?0:3);
                if(q<.52f) hist(1);
                if(.77f<q&&q<1) hist(2);
                if(q>=1&&q<1.23)hist(4);
            }
        }
        for(auto [u,t]:{E{0,3},E{1,3},E{0,1},E{2,4},E{0,4},E{1,2}}){
            *v++=sim(regions.data()+u*sp.n,regions.data()+t*sp.n,sp.n);
            *v++=sim(color[u],color[t],128);
            *v++=sim(labhist[u],labhist[t],48);
        }
        float tot=0,largest=0,cover=0,contrast=0,outside=0,ent=0,count=0;
        for(int i=0;i<sp.n;i++)if(regions[i]>0){
            float frac=regions[i]/(nx*ny);float ratio=min(1.f,A*frac/areas[i]);
            largest=max(largest,frac);cover+=frac*ratio;
            tot+=frac*min(1.f,(1-ratio)/max(.01f,ratio));
            if(ratio>.75f)contrast+=frac;
            if(ratio<.33f)outside+=frac;
            ent-=frac*logf(frac);count++;
        }
        *v++=tot;*v++=largest;*v++=cover;*v++=contrast;*v++=outside;*v++=ent;*v++=count;*v++=count/A;
        for(int kind=0;kind<2;kind++){
            const auto &q=kind?coarse:fine;
            float E=q.rect(x,y,r,b).e/A;
            float eps=.03f;
            *v++=E;*v++=E/(eps+q.data.back().e/(w*h));
            *v++=q.score(a);
            float m=0,lo=1e5f,hi=0;
            for(int i=0;i<3;i++)for(int j=0;j<3;j++){
                int x0=x+W*j/3,x1=x+W*(j+1)/3,y0=y+H*i/3,y1=y+H*(i+1)/3;
                float e=q.rect(x0,y0,x1,y1).e/((x1-x0)*(y1-y0));
                m+=e*e;hi=max(hi,e);lo=min(lo,e);
                if(i==1&&j==1)*v++=e/(eps+E);
            }
            *v++=lo/(eps+E);*v++=hi/(eps+E);*v++=m/((E+eps)*(E+eps));
            for(int d:{1,2,3}){
                int dx=d==1?2:(d==2?max(2,W/10):max(2,W/4)),dy=d==1?2:(d==2?max(2,H/10):max(2,H/4));
                int u=max(0,x-dx),t=max(0,y-dy),U=min(w,r+dx),T=min(h,b+dy);
                float outer=(q.rect(u,t,U,T).e-E*A)/max(1.f,(U-u)*(T-t)-A);
                float inner=q.rect(x+dx,y+dy,r-dx,b-dy).e/max(1,(W-2*dx)*(H-2*dy));
                *v++=outer;*v++=outer/(E+eps);*v++=inner/(E+eps);*v++=inner/(outer+eps);
                auto l=q.rect(u,y,x+dx,b)*(1.f/(H*(x+dx-u))),rt=q.rect(r-dx,y,U,b)*(1.f/(H*(U-r+dx)));
                auto top=q.rect(x,t,r,y+dy)*(1.f/(W*(y+dy-t))),bot=q.rect(x,b-dy,r,T)*(1.f/(W*(T-b+dy)));
                float cross=l.y+rt.y+top.x+bot.x,along=l.x+rt.x+top.y+bot.y;
                *v++=cross/(E+eps);*v++=along/(E+eps);*v++=along/(cross+eps);
                *v++=max({l.y,rt.y,top.x,bot.x})/(E+eps);
                *v++=min({l.x,rt.x,top.y,bot.y})/(E+eps);
                *v++=(l.e+rt.e)/(top.e+bot.e+eps);*v++=bot.e/(top.e+eps);
            }
        }
        return v-out;
    }
};
extern "C" void quality(int W,int H,const byte_t* a,const byte_t*b,int n,const int*boxes,float*out,int d){
    Quality q(W,H,a,b);
    for(int i=0;i<n;i++){
        auto z=boxes+i*4;
        int k=q.measure({z[0],z[1],z[2],z[3]},out+i*d);
        if(k!=d)abort();
    }
}
