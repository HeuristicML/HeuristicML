#pragma once
#include "features.h"

// Supplementary observations along different co-moving frames
struct Tend {
    const Lead &l;
    const Atmos&a;
    Tend(const Lead&lead):l(lead),a(lead.a){}
    template<class B>
    void build(const Lead::Sample&h,B&b)const{
        V x=h.x,p=h.pos;
        auto z=h.z;float t=l.t;
        Width w=l.w;
        Mi o(x);
        V v=o.v(a.s),vc=o.v(a.vc),va=o.v(a.va),vw=o.v(a.vw),vg=o.v(a.vg);
        V mean=(p-x)/t;
        const char*paths[]={"short","cell","adv","wave","storm"};
        int i=0;
        for(V u:{v,vc,va,vw,vg}){
            const char*n=paths[i++];
            V y=p-u*t;
            auto now=a.cur.at(w,y);
            auto lag=a.hist[1].at(w,y-u);
            auto behind=a.hist[2].at(w,y-u*2.f);
            auto ahead=a.hist[1].at(w,x-u);
            auto loc=a.cur.at(l.wsmall,y);
            auto wide=a.cur.at(l.wbig,y);
            b.dif(now[0]-lag[0],n,2.f);
            b.dif(now[0]-behind[0],n,2.f);
            b.dif(z[0]-ahead[0],n,2.f);
            b.dif(loc[0]-z[0],n,2.f);
            b.dif(wide[0]-z[0],n,2.f);
            b.num(now.sd()*3,n);
            b.num(now[0]+(now[0]-lag[0])*(.22f+.058f*t)+(now[0]-behind[0])*(.09f+.02f*t),n);
        }
        // Trend in the local distribution through time at a range of spatial scales
        for(int j=0;j<3;j++){
            Width r=j==0?w:(j==1?l.wbig:Width(24));
            auto now=a.cur.at(r,x);
            auto f=a.hist[1].at(r,x-v);
            auto g=a.hist[2].at(r,x-v*2.f);
            auto w=a.hist[3].at(r,x-v*3.f);
            auto s=a.hist[5].at(r,x-mean*5.f);
            auto prev=f*.51f+g*.27f+w*.16f+s*.06f;
            auto early=(a.hist[8].at(r,x-vg*8.f)+a.hist[12].at(r,x-vg*12.f))*.5f;
            auto mid=(w+s)*.5f;
            b.dif(now[0]-prev[0],"trend",2.5f);
            b.dif(now[0]-f[0],"last",3.f);
            b.dif(now[0]-mid[0],"mid",2.f);
            b.dif(now[0]-early[0],"early",1.6f);
            b.dif(now[0]+mid[0]-2*f[0],"accel",1.6f);
            b.dif(now.sd()-f.sd(),"slopeSD",4.f);
            b.dif(now.sd()-prev.sd(),"slopeSD",4.f);
            b.dif(now.sd()-early.sd(),"slopeSD",4.f);
            b.num(abs(now[0]-prev[0])*4,"tMag");
            b.num(abs(now[0]-early[0])*3,"tMagE");
            for(int k=2;k<8;k++){
                b.dif(now[k]-prev[k],"evol",210.f);
                b.dif(mag(now[k])-mag(early[k]),"evolL",.8f);
            }
        }
    }
};

struct Evolution {
    const Atmos &a;
    Pyr<16> e,f;
    Pyr<8> p;
    Evolution(const Atmos &a):a(a){
        e.im[0].resize(S);f.im[0].resize(S);p.im[0].resize(S);
        for(int i=0;i<N;i++)for(int j=0;j<N;j++){
            int k=i*N+j;V x{float(j),float(i)};Mi o(x);
            V v=o.v(a.s),vg=o.v(a.vg),vw=o.v(a.vw);
            Stats z=a.cur.im[0][k];float y=z[0];
            float v0[7];v0[0]=y;int g=1;
            float hi=0,lo=255,sm=0,sm2=0;
            for(int lag:{1,2,3,5,8,12}){
                V pos=x-mix(v,mix(vg,vw,.25f),bound((lag-1.f)/4))*lag;
                float t=a.hist[lag].at(lag<=2?0:1,pos)[0];
                v0[g++]=t;
                hi=max(hi,t);lo=min(lo,t);sm+=t;sm2+=t*t;
            }
            sm/=6;
            float last=v0[1];float prev=.5f*last+.3f*v0[2]+.2f*v0[3];
            float d=y-prev,d1=y-last;
            float r=(v0[1]-v0[2]);
            Vec<16> ev={d,abs(d),d*d,d*(y+prev),bound(d1,-30,30),abs(d1),d1*d1,abs(r),
                         y*last,last,last*last,prev*prev, bound(d/12,-1,1),bound((y-sm)/12,-1,1),
                         bound(d1*r/300,-1,1),bound((prev-sm)*d/600,-1,1)};
            e.im[0][k]=ev;
            Vec<16> life={sm,sm*sm,sqrt(max(0.f,sm2/6-sm*sm)),hi,lo,y>hi?y-hi:0, max(0.f,lo-y),abs(y-sm)};
            for(int h=0;h<4;h++){
                float age=soft(y,h+2);
                float count=age;
                for(int g=1;g<7;g++){
                    age=min(age,soft(v0[g],h+2));
                    count+=age;
                }
                life[8+2*h]=count*(1.f/7);
                life[9+2*h]=soft(hi,h+2);
            }
            f.im[0][k]=life;
            // texture energy at successive bands
            auto y1=a.cur.at(1,x)[0],y2=a.cur.at(2,x)[0],y3=a.cur.at(3,x)[0];
            auto old1=a.hist[1].at(1,x-v)[0];
            V slope={a.cur.at(1,x+V{1.5f,0})[0]-a.cur.at(1,x-V{1.5f,0})[0],
                     a.cur.at(1,x+V{0,1.5f})[0]-a.cur.at(1,x-V{0,1.5f})[0]};
            p.im[0][k]={abs(y-y1),abs(y1-y2),abs(y2-y3),abs(last-old1),length(slope),
                        bound((y-220.f)/30.f),sq(y-135)*bound((y-132)/12),bound((y-110)/8)*bound((138-y)/8)};
        }
        for(int i=1;i<=6;i++){e.reduce(i);f.reduce(i);p.reduce(i);}
    }
    template<class B>
    void build(const Lead::Sample&h,const Lead&l,B&b)const{
        for(int r=0;r<3;r++){
            auto w=r==0?l.w:r==1?Width(8):Width(25);
            auto z=a.cur.at(w,h.x);
            auto q=e.at(w,h.x);auto s=f.at(w,h.x);auto t=p.at(w,h.x);
            float y=z[0];float std=z.sd();
            b.dif(q[0],"eLag",2.f);
            b.num(q[1]*4,"eAbs");
            b.num(sqrt(q[2])*4,"eRms");
            b.dif(q[0]/(4+q[1]),"eTrend",120.f);
            b.dif(q[3]/330.f,"e2Lag",3.f);
            b.dif(q[4],"eLag1",4.f);
            b.num(q[5]*6,"eAbs1");
            b.num(sqrt(q[6])*4,"eRms1");
            b.num(q[7]*6,"eAbs2");
            b.dif(q[5]-q[7],"eAbsDiff",6);
            float sd=sqrt(max(0.f,q[10]-sq(q[9])));
            float sd2=sqrt(max(0.f,q[11]-sq(y-q[0])));
            b.dif((q[8]-y*q[9])/(25+std*sd),"eCorr",128);
            b.num(sd*3,"eSD");b.dif(std-sd,"eSDdiff",5);
            b.dif(std-sd2,"eSDlong",4);
            for(int d:{12,13,14,15})b.dif(q[d],"eTrend2",128);
            b.num(s[0],"lifeMean");b.num(sqrt(max(0.f,s[1]-sq(s[0])))*3,"lifeSD");
            b.num(s[2]*4,"lifeVar");b.num(s[3],"lifeHi");b.num(s[4],"lifeLo");
            b.num(s[5]*4,"lifeNew");b.num(s[6]*4,"lifeLow");b.num(s[7]*4,"lifeDev");
            for(int d=8;d<16;d++)b.num(mag(s[d]),"lifeAge");
            for(int d=0;d<4;d++)b.num(t[d]*12,"texture");
            b.num(t[4]*4,"gradMean");b.num(mag(t[5]),"veryHigh");b.num(sqrt(t[6])*2,"excess");b.num(mag(t[7]),"flat");
        }
    }
};
