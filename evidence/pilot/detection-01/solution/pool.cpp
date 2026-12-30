#include "base.h"
namespace rescore {
constexpr int C=20;
struct Region {Box b;float seg,sim,rank,frac,support,quality,edge[12],W,H;float mix[C],gen[C];};
struct Config {float mf,sf,mh,sh,mm,sm,mg,sg,ar,sar,sz,ssz,xx,yy,sy,num;};
struct Label {float c;Box b;float diff,t,p;};
struct Stats {
 float f,z,h,hm,hg,v,aspect,size,ax,ay,comb;
 float ca,cs;
};
extern "C" void scorefeat(int n,const Region*r,const float*fv,const float*global,const Config *cal,const Label*labels,int nl,
    int top,int nf,float*out,float*info,int seed){
 if(n<=0)return;
 mt19937 gen(seed);
 vector<Stats>a(n*C);float peaks[C]={},ph[C]={};
 for(int i=0;i<n;i++){
  const auto &q=r[i];const Box &b=q.b;
  float ratio=logf(b.w()/b.h());float size=.5f*logf(b.a()/(q.W*q.H));float ux=b.cx()/q.W,uy=b.cy()/q.H;
  for(int c=0;c<C;c++){
   auto &t=a[c*n+i];auto &w=cal[c];
   float score=fv[i*C+c];t.z=(score-w.mf)/w.sf;t.f=t.z*.32f-1.46f;
   t.h=(.64f*q.mix[c]+.36f*q.gen[c]-w.mh)/w.sh;
   t.hm=(q.mix[c]-w.mm)/w.sm;t.hg=(q.gen[c]-w.mg)/w.sg;
   t.v=global[c];t.aspect=(ratio-w.ar)/w.sar;t.size=(size-w.sz)/w.ssz;t.ax=abs(ux-.5f)/w.xx;t.ay=(uy-w.yy)/w.sy;
   t.ca=min(9.f,sqr(t.aspect));t.cs=min(9.f,sqr(t.size));
   t.comb=t.z+.21f*t.h-.157f*t.ca-.087f*t.cs-.046f*(sqr(t.ax)+sqr(t.ay))+.07f*logf(.2f+q.quality);
   peaks[c]=max(peaks[c],t.z);ph[c]=max(ph[c],t.h);
  }
 }
 for(int c=0;c<C;c++){
  auto t=&a[c*n];auto &w=cal[c];
  vector<int> order(n);iota(order.begin(),order.end(),0);int m=min(n,32);
  auto cmp=[&](int i,int j){return .7f*t[i].comb+.3f*t[i].z>.7f*t[j].comb+.3f*t[j].z;};
  partial_sort(order.begin(),order.begin()+m,order.end(),cmp);
  int best=order[0],hi=0,fi=0;float avF=0,avH=0;
  for(int i=0;i<n;i++){
   if(t[i].z>t[fi].z)fi=i;
   if(t[i].h>t[hi].h)hi=i;
   avF+=t[i].z;avH+=t[i].h;
  }
  float bestOther=0,bestG=-3.f,bestNon=0;
  for(int j=0;j<C;j++)if(c!=j){bestOther=max(bestOther,peaks[j]);bestG=max(bestG,global[j]);bestNon=max(bestNon,peaks[j]+.4f*global[j]);}
  for(int l=0;l<top;l++,out+=nf,info+=8){
   int p=l;
   if(seed>=0&&l>=4)p=4+int((l-4+(gen()%1000)*.001f)*(m-4)/(top-4));
   if(p>=m) {fill(out,out+nf,0.f);fill(info,info+8,0.f);info[7]=-1;continue;}
   int i=order[p];const auto &q=r[i];const Box &b=q.b;const auto &u=t[i];
   float ov=0,diff=0;
   for(int j=0;j<nl;j++)if(labels[j].c==c){
    float o=b.iou(labels[j].b);if(o>ov){diff=labels[j].diff;ov=o;}
   }
   info[0]=b.x;info[1]=b.y;info[2]=b.X;info[3]=b.Y;info[4]=ov;info[5]=diff;info[6]=u.z;info[7]=i;
   float *x=out;
   // primary classifier and contextual evidence
   *x++=u.z;*x++=fv[i*C+c]/(-w.mf);*x++=u.h;*x++=u.hm;*x++=u.hg;*x++=global[c];*x++=u.comb;
   *x++=u.z+.33f*u.h;*x++=u.z+.55f*u.v;*x++=u.comb+.66f*u.v;
   *x++=avF/n;*x++=avH/n;*x++=u.z-avF/n;*x++=u.h-avH/n;
   *x++=peaks[c];*x++=ph[c];*x++=t[best].comb;*x++=t[fi].h;
   *x++=t[hi].z;*x++=u.z-peaks[c];*x++=u.h-ph[c];*x++=u.comb-t[best].comb;
   *x++=b.iou(r[fi].b);*x++=b.iou(r[hi].b);*x++=b.iou(r[best].b);
   *x++=abs(u.aspect);*x++=u.aspect;*x++=abs(u.size);*x++=u.size;*x++=u.ax;*x++=u.ay;
   *x++=u.ca+.6f*u.cs+.36f*(sqr(u.ax)+sqr(u.ay));
   // geometry, objectness
   *x++=b.w()/b.h();*x++=b.a()/(q.W*q.H);*x++=abs(.5f-b.cx()/q.W);*x++=b.cy()/q.H;
   *x++=min(b.x,q.W-b.X)/b.w();*x++=b.y/b.h();*x++=(q.H-b.Y)/b.h();
   *x++=(b.x<=1)+(b.y<=1)+(b.X>=q.W-1)+(b.Y>=q.H-1);
   *x++=q.quality;*x++=q.rank;*x++=q.frac;*x++=q.support;
   float in=q.edge[0],fr=q.edge[3],ex=q.edge[2];
   *x++=in;*x++=q.edge[1];*x++=ex;*x++=fr;*x++=in/(ex+.04f);*x++=fr/(in+.04f);
   float meanP=0,meanQ=0,mx=0,mn=2;
   for(int j=0;j<4;j++){
    float p=q.edge[4+j],o=q.edge[8+j];meanP+=p;meanQ+=o;
    mn=min(mn,p);mx=max(mx,p);
   }
   *x++=meanP;*x++=meanQ;*x++=mn;*x++=mx;*x++=meanP/(meanQ+.05f);*x++=meanP/(in+.05f);
   // local competition
   float cx=0,ch=0,cs=0,cg=0;
   for(int j=0;j<C;j++)if(j!=c){
    auto &h=a[j*n+i];cx=max(cx,h.z);ch=max(ch,h.h);cs=max(cs,h.comb);cg=max(cg,h.z+.6f*global[j]);
   }
   *x++=cx;*x++=ch;*x++=cg;*x++=u.z-cx;*x++=u.comb-cs;*x++=u.z+.6f*u.v-cg;
   *x++=bestOther;*x++=bestG;*x++=global[c]-bestG;*x++=peaks[c]-bestOther;
   float loc=0,cons=0,mc=0,mm=0,mh=0,oc=0,os=0,ol=0,op=0,mp=0,mp2=0,inside=0,outside=0;
   float mass=0,iou=0,wt=0,ws=0,wh=0,zz=0,hh=0,sh=0;
   for(int j=0;j<n;j++){
    if(j==i)continue;const Box &v=r[j].b;float it=b.inter(v);float o=it/(b.a()+v.a()-it);
    if(o<.22f){oc=max(oc,t[j].comb);op=max(op,t[j].z);}
    if(it>.65f*v.a()&&v.a()<.60f*b.a()){os=max(os,t[j].z);inside=max(inside,t[j].comb);}
    if(it>.65f*b.a()&&b.a()<.60f*v.a()){ol=max(ol,t[j].z);outside=max(outside,t[j].comb);}
    if(o>.45f){
     loc+=1;cons+=t[j].z;mm=max(mm,t[j].z);mh=max(mh,t[j].h);mc=max(mc,t[j].comb);
    }
    if(o>.1f){mp=max(mp,t[j].z+2.f*o);mp2=max(mp2,t[j].h+1.6f*o);}
    if(o>.29f){
     float t0=sqr(sqr(o));wt+=t0;ws+=t0*t[j].z;wh+=t0*t[j].h;
    }
   }
   for(int j=0;j<min(18,m);j++){
    int k=order[j];float o=b.iou(r[k].b);float z=expf(min(0.f,1.7f*(t[k].comb-t[best].comb)));
    iou+=z*o;mass+=z;
   }
   *x++=loc;*x++=cons/(loc+.1f);*x++=wt;*x++=ws/(wt+.05f);*x++=wh/(wt+.05f);
   *x++=mm;*x++=mh;*x++=mc;*x++=u.z-mm;*x++=u.comb-mc;
   *x++=oc;*x++=op;*x++=os;*x++=ol;*x++=inside;*x++=outside;
   *x++=u.z-op;*x++=u.z-max(os,ol);*x++=mp;*x++=mp2;
   *x++=mass;*x++=iou/mass;*x++=p;
   *x++=w.ar;*x++=w.sz;*x++=w.sar;*x++=w.ssz;*x++=w.num;
   *x++=c;
   if(x-out>nf)abort();
   fill(x,out+nf,0.f);
  }
 }
}
// score-weighted box voting and suppression
extern "C" void nmsvote(int n,int top,const float*info,const float*score,float vote,float temp,float threshold,float pen,float*out,int count){
 vector<float> s(top);vector<int>ids(top);vector<Box> bb(top);
 for(int a=0;a<n;a++,score+=top,info+=top*8,out+=count*5){
  for(int i=0;i<top;i++){
   bb[i]=*(const Box*)(info+8*i);s[i]=info[8*i+7]<0?-1e8f:score[i];
  }
  for(int k=0;k<count;k++){
   int j=max_element(s.begin(),s.end())-s.begin();float best=s[j];
   float*q=out+5*k;q[4]=best;
   if(best<-1e5f){fill(q,q+4,0.f);continue;}
   const Box&b=bb[j];float wx=0,wy=0,wX=0,wY=0,mass=0;
   for(int i=0;i<top;i++){
    const Box &v=bb[i];float t=b.iou(v);
    if(t>.32f&&s[i]>-1e5f){
     float p=expf(temp*(s[i]-best))*(.55f+t);
     wx+=p*v.x;wy+=p*v.y;wX+=p*v.X;wY+=p*v.Y;mass+=p;
    }
   }
   float w=vote/max(1.e-6f,mass);
   Box v={b.x*(1-vote)+w*wx,b.y*(1-vote)+w*wy,b.X*(1-vote)+w*wX,b.Y*(1-vote)+w*wY};
   memcpy(q,&v,sizeof(v));s[j]=-1.e8f;
   for(int i=0;i<top;i++){
    float t=max(v.iou(bb[i]),b.iou(bb[i]));
    if(t>threshold)s[i]=-1.e8f;
    else s[i]-=pen*t*t;
   }
  }
 }
}
}
namespace rescore {
extern "C" void parts(int n,const float*s,const float*cal,int top,int nf,float*out,const float*info){
 // six evidence channels: 4x4, 2x2, global, surround, and color inside/outside
 vector<float>u(n*6);
 for(int c=0;c<C;c++){
  float peak[6]={},best=0,mx=0,sum=0;int bi=0;
  for(int i=0;i<n;i++){
   auto p=u.data()+6*i;
   for(int k=0;k<6;k++){
    int t=k*C+c;float z=(s[i*120+t]-cal[t])/cal[120+t];p[k]=z;peak[k]=max(peak[k],z);
   }
   float a=.55f*p[0]+.27f*p[1]+.18f*p[2];float b=.68f*p[3]+.32f*p[5];
   if(a>best){best=a;bi=i;}
   mx=max(b,mx);sum+=a;
  }
  for(int j=0;j<top;j++,info+=8,out+=nf){
   int i=info[7];if(i<0)continue;auto p=u.data()+6*i;auto x=out+95;
   float a=.55f*p[0]+.27f*p[1]+.18f*p[2],b=.68f*p[3]+.32f*p[5];
   for(int k=0;k<6;k++)*x++=p[k];
   *x++=a;*x++=b;*x++=a-b;*x++=p[0]-p[2];*x++=p[0]-p[3];
   *x++=p[0]+.30f*out[2];*x++=a+.26f*out[2];
   *x++=a+.33f*out[5]+.12f*out[2];*x++=p[0]-peak[0];*x++=p[3]-peak[3];
   *x++=peak[0];*x++=peak[4];*x++=a-best;*x++=a-sum/n;*x++=out[6]+.60f*(a-b);
   *x++=mx;*x++=best;
  }
 }
}
}
