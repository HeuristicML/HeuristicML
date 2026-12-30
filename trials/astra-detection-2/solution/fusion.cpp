#include "util.h"
namespace stacker {
constexpr int C=20;
constexpr int R=40;
struct Hit:Det {float c;};
struct Geo {
 float size,asp,x,y,obj,pos,trunc,tdis,ez;
};
struct Context {
 float s=0,ms=-1e6f,var=0;
 float h=-1e6f,mix=-1e6f,com=-1e6f;
 void update(float a){s+=a;var+=a*a;ms=max(ms,a);}
 void norm(int n){s/=n;var=sqrtf(pos(var/n-s*s));}
};
struct Evidence {
 float z,shape,size,pos,geo,hog,raw,hits,over,hnear,mix,sem;
 int hi;
};
struct Prior {
 float shape[R],size[R],x[R],y[R],both[R][R],xy[R][R];
 float freq,marea,masp,vasp;
};
struct BoxScore {float a;int i;};
}
// Cross-model score fusion. Only retain competitive region/class pairs for the classifier.
extern "C" int makepairs(int n,const Det *B,int nodim,const float *O,int hd,const stacker::Hit *H,int nf,const float *feat,int ng,const float *globs,const stacker::Prior *pri,
 int M,int stride,float *X,int *inds,int *nfeat){
 using namespace stacker;
 float w=B[0].u,h=B[0].v;
 vector<Geo> geom(n);vector<Evidence> ev(C*n);
 vector<vector<int>> hits(C);
 vector<float> allfv(n,-10),allhog(n,-10),allmix(n,-10);
 float global=-1e5,eh=0,eh2=0,top=-1;
 Context ctxt[C];
 EACH(i,hd){int c=int(H[i].c);hits[c].push_back(i);ctxt[c].h=max(ctxt[c].h,H[i].s);}
 EACH(j,n){
   float a=B[j].s;eh+=a;eh2+=a*a;top=max(top,a);
 }
 eh/=n;eh2=sqrtf(pos(eh2/n-sq(eh))+.0004f);
 auto idx=[](float u){return max(0,min(R-1,int(u*R)));};
 EACH(j,n){
  auto &b=B[j];float l=b.x/w,t=b.y/h,r=b.u/w,u=b.v/h;
  auto &g=geom[j];
  g.size=.5f*logf(b.a()/(w*h));g.asp=logf(b.w()/b.h());g.x=abs((r+l)-1);g.y=(t+u)*.5f;
  g.pos=sqrtf(sq(g.x)+sq(g.y*2-1));
  g.ez=(b.s-eh)/eh2;
  g.obj=nodim>26?logf(O[nodim*j+26]+.01f):0;
  int a=idx(.5f+g.asp/4),z=idx(1+g.size/3.75f),x=idx(g.x),y=idx(g.y);
  g.trunc=(l<.015f)+(r>.985f)+(t<.015f)+(u>.985f);
  g.tdis=min(min(l,1-r),min(t,1-u));
  EACH(c,C){
    auto &v=ev[j*C+c];v.z=feat[(j*C+c)*nf];
    auto &p=pri[c];
    v.shape=p.shape[a];v.size=p.size[z];v.pos=p.xy[x][y];v.geo=p.both[a][z];
    v.hog=-2;v.raw=-2;v.hits=0;v.over=0;v.hnear=0;v.hi=-1;
    allfv[j]=max(allfv[j],v.z);ctxt[c].update(v.z);
  }
  EACH(i,hd){
    auto &d=H[i];float o=b.iou(d);
    if(o<.14f)continue;
    int c=int(d.c);auto &v=ev[j*C+c];
    float z=d.s+3.8f*(o-.55f);
    if(z>v.hog){v.hog=z;v.raw=d.s;v.over=o;v.hi=i;}
    v.hits+=pos(o-.22f)*pos(d.s-2.45f);
    v.hnear=max(v.hnear,o);
    allhog[j]=max(allhog[j],z);
  }
  EACH(c,C){
    auto &v=ev[j*C+c];
    // ordering for pruning
    float m=v.z+.70f*pos(v.hog-3.85f)+.27f*v.shape+.10f*v.size+.10f*v.pos+.16f*g.ez+.24f*g.size+.14f*g.obj;
    v.sem=v.z+.74f*globs[c*ng]+.44f*pos(v.hog-3.5f);
    v.mix=m;
    allmix[j]=max(allmix[j],m);ctxt[c].mix=max(ctxt[c].mix,m);
  }
 }
 EACH(c,C){ctxt[c].norm(n);ctxt[c].h=max(ctxt[c].h,1.f);global=max(global,globs[c*ng]);}
 int nn=0;
 vector<BoxScore> order(n);
 EACH(c,C){
  const float *glob=globs+c*ng;auto &ct=ctxt[c];auto &pr=pri[c];
  EACH(j,n)order[j]={ev[j*C+c].mix,j};
  int count=min(n,M);
  partial_sort(order.begin(),order.begin()+count,order.end(),[](auto a,auto b){return a.a>b.a;});
  float mass=0;EACH(l,min(10,n))mass+=order[l].a;
  EACH(k,count){
   int j=order[k].i;
   auto &v=ev[j*C+c];auto &b=B[j];auto &g=geom[j];
   float *out=X+nn*stride,*p=out;
   inds[2*nn]=j;inds[2*nn+1]=c;nn++;
   // Global scores and class context
   EACH(f,ng)*p++=glob[f];
   *p++=glob[0]-global;
   *p++=ct.ms;*p++=ct.s;*p++=ct.var;*p++=ct.mix;*p++=ct.h;
   *p++=ct.ms+glob[0];*p++=ct.mix+.85f*glob[0];
   *p++=pr.freq;*p++=pr.marea;*p++=pr.masp;*p++=pr.vasp;
   // geometry
   *p++=g.size;*p++=g.asp;*p++=abs(g.asp);
   *p++=b.w()/w;*p++=b.h()/h;
   *p++=g.x;*p++=g.y;*p++=g.pos;*p++=g.tdis;*p++=g.trunc;
   *p++=v.shape;*p++=v.size;*p++=v.pos;*p++=v.geo;
   *p++=v.geo+v.pos;*p++=v.geo+g.size+v.pos;
   *p++=v.shape+v.size;
   *p++=abs(g.asp-pr.masp)/(.1f+pr.vasp);
   // semantic support from regional classifiers
   EACH(f,nf)*p++=feat[(j*C+c)*nf+f];
   *p++=v.z-ct.ms;*p++=(v.z-ct.s)/(.1f+ct.var);
   *p++=v.z-allfv[j];*p++=allfv[j];
   *p++=v.mix;*p++=v.mix-ct.mix;*p++=v.mix-allmix[j];
   *p++=v.hog;*p++=v.raw;*p++=v.over;*p++=v.hnear;*p++=v.hits;
   *p++=v.hog-ct.h;*p++=allhog[j];*p++=v.hog-allhog[j];
   *p++=v.z+glob[0]*.85f;*p++=v.z+.67f*pos(v.hog-3.5f);
   *p++=v.mix+glob[0]*.67f;*p++=v.mix+glob[0]*.35f+v.geo*.18f;
   *p++=k;
   // pool evidence over nearby, inside, containing boxes
   float sum=0,wt=0,hm=0,mm=0,avgfv=0,wi=0;
   float inner=-3,outer=-3,best=-3,maxin=-3,maxout=-3,agree=-3,other=-3,hits_=0;
   float a=b.a();
   EACH(i,n)if(i!=j){
     auto &bb=B[i];auto &u=ev[i*C+c];float inter=b.in(bb),ar=bb.a();
     if(inter<.12f*min(a,ar))continue;
     float o=inter/(a+ar-inter);
     if(inter>.60f*ar && ar<a*.74f){inner=max(inner,u.z);maxin=max(maxin,u.mix);float w=inter/ar;avgfv+=u.z*w;wi+=w;}
     if(inter>.60f*a && ar*.74f>a){outer=max(outer,u.z);maxout=max(maxout,u.mix);}
     if(o<.16f)continue;
     float f=sq(o);
     sum+=u.z*f;hm+=max(2.f,u.hog)*f;mm+=u.mix*f;wt+=f;
     hits_+=f*pos(u.z-1);
     best=max(best,u.z+2*o);agree=max(agree,u.mix+2*o);other=max(other,allfv[i]+2*o);
   }
   *p++=sum/(wt+.10f);*p++=wt;*p++=hm/(wt+.1f);*p++=mm/(wt+.10f);*p++=v.z-sum/(wt+.10f);
   *p++=v.z-inner;*p++=v.z-outer;*p++=v.mix-maxin;*p++=v.mix-maxout;
   *p++=inner;*p++=outer;*p++=avgfv/(wi+1.f);
   *p++=hits_;*p++=best;*p++=agree;*p++=other;*p++=v.z-best;*p++=v.mix-agree;
   *p++=agree+.6f*glob[0];*p++=v.mix+.5f*agree+.7f*glob[0]+.36f*v.shape;
   // Compare strong hypotheses and their geometry, across class and position
   float peak=-3,alt=-3,topsem=-3,ds=0,peer=-5,inside=-5,neighbor=-5,near=-5,cont=-5,nsem=-4,bf=0;
   float ac=0,ovm=0,csum=0,sz=0,szwt=0,szpos=0,cc=0,frac=0,den=0;
   EACH(q,C)if(q!=c){auto &z=ev[j*C+q];
      alt=max(alt,z.z);peak=max(peak,z.mix);topsem=max(topsem,z.sem);
      ds=max(ds,z.mix+.7f*globs[ng*q]);
   }
   EACH(l,min(n,28))if(k!=l){
     int t=order[l].i;auto &u=ev[t*C+c];auto &y=B[t];auto &r=geom[t];
     float o=y.iou(b),md=abs(g.size-r.size),distance=sq((b.cx()-y.cx())/b.w())+sq((b.cy()-y.cy())/b.h());
     if(o<.1f){
        peer=max(peer,u.mix-.6f*abs(r.asp-g.asp)-1.35f*md);
        neighbor=max(neighbor,u.mix);
     }
     if(l==0)bf=o;
     float prob=expf(min(0.f,1.6f*(u.mix-ct.mix)));
     ac+=prob;ovm+=o*prob;
     float t1=prob/(1+2*distance)*(o+.08f);
     sz+=t1*(r.size-g.size);szwt+=t1;csum+=t1*(r.asp-g.asp);
     szpos+=t1*min(1.f,distance);
     if(o>.25f){cc+=prob;cont=max(cont,u.mix);nsem=max(nsem,u.sem);}
     if(o>.18f){frac+=o*prob;den+=o;}
     if(distance<.22f)inside=max(inside,u.mix-1.f*md);
   }
   *p++=v.z-alt;*p++=v.mix-peak;*p++=v.sem;*p++=v.sem-topsem;*p++=topsem;
   *p++=v.mix+.7f*glob[0]-ds;*p++=mass*.1f;*p++=v.mix-.1f*mass;
   *p++=ct.mix-.1f*mass;*p++=ct.mix-ct.ms;
   *p++=peer;*p++=peer-neighbor;*p++=neighbor;*p++=v.mix-neighbor;*p++=bf;
   *p++=ovm/(.15f+ac);*p++=cc;*p++=frac/(.3f+den);
   *p++=cont;*p++=v.mix-cont;*p++=v.mix-inside;
   *p++=nsem;*p++=v.sem-nsem;*p++=sz/(szwt+.1f);*p++=szpos/(szwt+.1f);*p++=abs(csum)/(szwt+.1f);
   *p++=v.z+.5f*glob[0]+.45f*g.obj;
   *p++=v.mix+.44f*glob[0]+.25f*g.obj+.24f*v.shape;
   // Objectness
   *p++=g.ez;*p++=(b.s-eh)/(.1f+top-eh);*p++=top;*p++=eh;
   EACH(o,nodim)*p++=O[j*nodim+o];
   *nfeat=p-out;
  }
 }
 return nn;
}
