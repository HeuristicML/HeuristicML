#include "util.h"
namespace reg {
struct R:Det {float c;};
struct View {
 int side;float w,h;
 bool vert()const{return side%2;}
 bool near()const{return side<2;}
 float dim(Box b)const{return vert()?b.h():b.w();}
 float axis()const{return vert()?h:w;}
 float orth()const{return vert()?w:h;}
 float height(Box b)const{return vert()?b.w():b.h();}
 float cen(Box b)const{float x=vert()?b.cy():b.cx();return near()?x:axis()-x;}
 float lo(Box b)const{return cen(b)-dim(b)*.5f;}
 float hi(Box b)const{return cen(b)+dim(b)*.5f;}
 float oth(Box b)const{return vert()?b.cx():b.cy();}
 int index(int x,int y)const{
  if(!near())x=int(axis())-1-x;
  return vert()?x*int(w)+y:y*int(w)+x;
 }
};
struct Evidence {
 float sum=0,d=0,d2=0,mi=0,ma=0,ex=0,sh=0,sp=0;
 void add(float delta,float wt){
   sum+=wt;d+=delta*wt;d2+=sq(delta)*wt;
   if(delta<-.04f)mi+=wt;if(delta>.04f)ma+=wt;
   ex=max(ex,wt*pos(delta));sh=max(sh,wt*pos(-delta));sp=max(sp,wt);
 }
 void write(float *&p){
   float a=sum+.00001f;
   *p++=sum;*p++=d/a;*p++=d2/a;*p++=sp;*p++=ex;*p++=sh;
   *p++=mi/a;*p++=ma/a;*p++=(ex-sh)/a;
 }
};
struct Grad {
 float mag=0,dx=0,dy=0;
};
void side(const R &s,const View &v,const vector<Grad> &edges,const unsigned char *im,const Det *b,int n,const int *ij,const float *prob,int nh,const R *h,const float *prior,float *x){
 float *p=x;int c=s.c;
 float L=v.dim(s),H=v.height(s),left=v.lo(s),right=v.hi(s),cen=v.cen(s),z=v.oth(s);
 float a=logf(L/H),q=logf(L/v.axis()),asp=prior[0]*(v.vert()?-1:1),d=a-asp;
 *p++=q;*p++=a;*p++=d;*p++=d/prior[1];*p++=asp;*p++=prior[1];*p++=prior[2];
 *p++=cen/v.axis();*p++=z/v.orth();*p++=v.vert()?v.side:0;
 *p++=left/v.axis();*p++=left/L;*p++=(v.axis()-right)/L;
 *p++=v.vert();*p++=H/v.orth();*p++=s.s;*p++=min(abs(z-H/2),abs(v.orth()-z-H/2))/H;
 Evidence e[5];
 EACH(i,n){
   auto &y=b[ij[2*i]];float ov=s.iou(y);
   if(ov<.13f)continue;
   float delta=(left-v.lo(y))/L;
   if(abs(delta)>.55f)continue;
   if(ij[2*i+1]!=c){e[4].add(delta,sq(prob[i])*ov);continue;}
   float dist=abs(v.hi(y)-right)/L+abs(v.oth(y)-z)/H+.5f*abs(v.height(y)-H)/H;
   e[0].add(delta,prob[i]*sq(ov));e[1].add(delta,sq(prob[i])*ov);
   e[2].add(delta,prob[i]*expf(-4*dist));
 }
 EACH(i,nh)if(h[i].c==c && s.iou(h[i])>.22f){
    e[3].add(clamp((left-v.lo(h[i]))/L,-.44f,.44f),expf(min(3.f,h[i].s-5))*sq(s.iou(h[i])));
 }
 for(auto &a:e)a.write(p);
 // parallel edge density profiles; appearance and color across the predicted boundary
 float width=max(L/32,1.f);float y0=z-H*.5f;
 auto profile=[&](int peak,float &m,float &g,float &u){
    m=0;g=0;u=0;
    
    int i0=max(1,int(left+(peak-1)*width)),i1=min(int(v.axis())-1,int(left+(peak+1)*width));
    
    for(int i=i0;i<i1;++i){
     float energy=0,par=0,count=0;
     for(int y=max(1,int(y0));y<min(int(v.orth())-1,int(z+H*.5f));y+=int(H/76)+1){
        int t=v.index(i,y);
        auto &a=edges[t];
        energy+=a.mag;par+=v.vert()?a.dy:a.dx;count++;

     }
     float a=par/(count+1);
     if(a>g){g=a;u=(left-(i+.5f))/L;}
     m+=energy/(count+1);
    }
    m/=max(1,i1-i0);
 };
 float energy[12],edge[12],delta[12];
 float inner=0,outer=0,peak=0,pos=0,wm=0,ws=0;
 EACH(i,12){
   profile(i*2-9,energy[i],edge[i],delta[i]);
   if(i<5)outer+=energy[i];if(i>=6)inner+=energy[i];
   if(i>=2&&i<9){float a=edge[i];if(a>peak){peak=a;pos=delta[i];}wm+=sq(a)*delta[i];ws+=sq(a);}
 }
 *p++=inner;*p++=outer;*p++=inner/(outer+25.f);*p++=peak;*p++=pos;*p++=wm/(ws+.01f);
 EACH(i,12){*p++=energy[i];*p++=edge[i];*p++=energy[i]/(inner+outer+1.f);*p++=edge[i]/(peak+1.f);}
 // contrast inside/outside at offsets
 float data[13][3]={};
 EACH(i,13){int cnt=0;
    int i0=int(left+(i-5)*L/12);i0=clamp(i0,0,int(v.axis())-1);
    for(int y=max(0,int(y0));y<min(int(v.orth()),int(z+H*.5f));y+=int(H/55)+1){
      int t=v.index(i0,y);
      EACH(j,3)data[i][j]+=im[3*t+j];cnt++;
    }
    EACH(j,3)data[i][j]/=max(1,cnt);
 }
 auto diff=[&](int i,int j){return sq((data[i][0]-data[j][0])*.56f)+sq(data[i][1]-data[j][1])+sq(data[i][2]-data[j][2]);};
 for(int i=1;i<11;i++){*p++=diff(i,i-1);*p++=diff(i,11)-diff(i,0);}
}
}
extern "C" void sidereg(int w,int h,const unsigned char *im,int m,const reg::R *s,const Det *b,int n,const int *ij,const float *prob,int nh,const reg::R *hog,const float *prior,float *out,int stride){
 using namespace reg;vector<Grad> edges(w*h);
 for(int i=w+1;i<w*h-w-1;i++){
   auto *q=im+i*3;auto &z=edges[i];
   float dx=float(q[3])-q[-3],dy=float(q[3*w])-q[-3*w];
   z.mag=sqrtf(dx*dx+dy*dy);z.dx=abs(dx);z.dy=abs(dy);
 }
 EACH(i,m)EACH(j,4){View v{j,float(w),float(h)};
   side(s[i],v,edges,im,b,n,ij,prob,nh,hog,prior+int(s[i].c)*3,out+(4*i+j)*stride);
 }
}
