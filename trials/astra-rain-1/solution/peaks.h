#pragma once
#include "features.h"

namespace cells {
constexpr int NG=16,U=N/NG;
struct Peak {
    V pos;
    float high,top,area[4],size;
    V shear;
    float sd;
};
struct Field {
    vector<Peak> peaks;
    vector<int> bins[NG*NG];
    static int zone(float v){return clamp(int(v/U),0,NG-1);}
    template<class F> inline void nearby(V pos,float r,F f)const{
        for(int i=zone(pos.y-r);i<=zone(pos.y+r);i++)for(int j=zone(pos.x-r);j<=zone(pos.x+r);j++){
            for(int k:bins[i*NG+j])f(peaks[k],k);
        }
    }
    void create(const u8*in,const Pyr<8>&a){
        const int n=N/2;
        vector<pair<float,int>> candidates;
        for(int i=0;i<n;i++)for(int j=0;j<n;j++){
            auto z=a.im[1][i*n+j];float val=z[0]+.19f*z.sd()+z[7]*6;
            if(val<118)continue;
            candidates.emplace_back(val,i*n+j);
        }
        sort(candidates.rbegin(),candidates.rend());
        vector<bool> marked(n*n,false);
        for(auto pr:candidates){
            if(marked[pr.second])continue;
            int i=pr.second/n,j=pr.second%n;
            for(int y=max(0,i-4);y<=min(n-1,i+4);y++)for(int x=max(0,j-4);x<=min(n-1,j+4);x++){
                if(sq(y-i)+sq(x-j)<=16)marked[y*n+x]=true;
            }
            int y0=2*i,x0=2*j;
            float high=pr.first,base=bound(.54f*high+39.f,96.f,170.f);
            Peak p{};V sum{},tensor{};float sm=0,sr=0;
            p.high=high;p.sd=a.im[1][i*n+j].sd();
            for(int y=max(0,y0-10);y<=min(N-1,y0+11);y++)for(int x=max(0,x0-10);x<=min(N-1,x0+11);x++){
                float dy=y-y0-.5f,dx=x-x0-.5f;float rr=dx*dx+dy*dy;
                float val=in[y*N+x];
                if(rr>118)continue;
                if(rr<36)p.top=max(p.top,val);
                for(int k=0;k<4;k++)p.area[k]+=float(val>=thresholds[k+2]);
                float wt=sq(max(0.f,val-base))/(1+rr/32);
                sum=sum+V{dx,dy}*wt;
                tensor=tensor+V{dx*dx-dy*dy,2*dx*dy}*wt;
                sr+=wt*rr;sm+=wt;
            }
            sm=max(sm,1.f);sum=sum/sm;tensor=tensor/sm;
            float r=max(.4f,sr/sm-sum.sq());
            p.size=sqrt(.5f*r);
            p.shear=(tensor-V{sum.x*sum.x-sum.y*sum.y,2*sum.x*sum.y})/r;
            p.pos=V{x0+.5f,y0+.5f}+sum;
            bins[zone(p.pos.y)*NG+zone(p.pos.x)].push_back(peaks.size());
            peaks.push_back(p);
        }
    }
};
struct Cell {
    V cen,vnear,vfar,vlin,vshort;
    V low[3];float maxslope[3];
    float nearness,isolated,age,valid,err,growth,lo,top,avg[2],marea[4];
    Peak r;
};
struct Tracker {
    vector<Cell> cells;
    Field past[13];
    Tracker(const u8*in,const Atmos&a){
        for(int j=0;j<=12;j++){
            const u8*pic=in+(12-j)*S;
            if(j==0)past[j].create(pic,a.cur);
            else if(!a.hist[j].im[1].empty())past[j].create(pic,a.hist[j]);
            else{Pyr<8> im;im.init(pic,2);past[j].create(pic,im);}
        }
        for(auto &p:past[0].peaks)cells.push_back(track(p,a));
    }
    Cell track(const Peak&p,const Atmos&a){
        Cell c{};c.r=p;V x=p.pos;
        Mi o(x);
        c.vnear=mix(o.v(a.vc),o.v(a.s),.32f);
        c.vfar=o.v(a.vg);
        auto &peaks=past[0];c.nearness=60.f;
        peaks.nearby(x,60,[&](const Peak&q,int){
            if(&q==&p)return;
            float d=length(q.pos-x);
            if(q.high>p.high-26.f)c.nearness=min(c.nearness,d);
            if(d<30)c.isolated+=max(0.f,q.high-138.f);
        });
        for(int j=0;j<3;j++){
            float r=7.f*(1<<j);
            V axis{};
            float mid=a.cur.at(j+2,x)[0],lo=mid;
            for(int d=0;d<12;d++){
                float th=(2.f*3.14159265f/12)*d;V u{cos(th),sin(th)};
                float val=a.cur.at(j+1,x+u*r)[0];
                lo=min(lo,val);axis=axis+u*val;
            }
            c.low[j]=axis*(1/6.f);c.maxslope[j]=p.high-lo;
        }
        V v0=mix(c.vnear,c.vfar,.55f);
        // Associate echo maxima backwards in time using an optical-flow prior
        const Peak* q[13]={&p};int last=0;
        for(int j=1;j<=12;j++){
            auto ref=q[last];float d=j-last;
            if(d>3)break;
            V v=last>0?mix(v0,(x-ref->pos)/last,bound(.15f*last,0,.66f)):v0;
            V goal=ref->pos-v*d;
            float best=1.1f;
            past[j].nearby(goal,12,[&](const Peak&m,int){
                float score=(goal-m.pos).sq()/sq(4.8f+1.35f*d)+
                    sq((m.high-ref->high)/(72.f+d*14.f))+(x-v0*j-m.pos).sq()/sq(6.2f+2.05f*j);
                if(score<best)q[j]=&m,best=score;
            });
            if(q[j])last=j;
        }
        c.age=last;c.lo=256;
        // Prior-regularized straight-line fit to the most recent peak positions
        auto fit=[&](int end,V prior,float lam,V&mid){
            V avg{},xy{};float dt=0,tt=0;
            float n=0;
            for(int j=0;j<=end;j++)if(q[j]){
                float w=(.5f+.5f*bound((q[j]->high-105.f)/110.f))*(j?1:1.8f);
                n+=w;avg=avg+q[j]->pos*w;dt+=j*w;xy=xy+q[j]->pos*(j*w);tt+=j*j*w;
            }
            V v=(avg*(dt/n)-xy+prior*lam)/(tt-dt*dt/n+lam);
            mid=(avg+v*dt)/n;
            return v;
        };
        c.vshort=fit(4,c.vnear,4.5f,c.cen);
        c.vlin=fit(10,v0,9.f,c.cen);
        float m[2]={};
        for(int j=0;j<13;j++)if(q[j]){
            ++c.valid;
            float delta=q[j]->high;
            if(j)c.top=max(c.top,delta);
            c.lo=min(c.lo,delta);
            c.avg[j>3]+=delta; m[j>3]++;
            for(int k=0;k<4;k++)c.marea[k]+=q[j]->area[k];
            c.err+=(c.cen-c.vlin*j-q[j]->pos).sq();
        }
        c.avg[0]/=m[0];if(m[1])c.avg[1]/=m[1];
        c.growth=p.high-c.avg[0];c.err=sqrt(c.err/c.valid);
        for(int k=0;k<4;k++)c.marea[k]/=c.valid;
        return c;
    }
};
struct Forecast {
    const Tracker &tr;
    struct Pred {
        V pos;
        V v;
        float size,lk,inv;
    };
    vector<Pred> pred;
    Field field;
    float t;
    Forecast(const Tracker&tr,int t):tr(tr),t(t){
        for(auto&c:tr.cells){
            Peak p=c.r;
            float r=bound(c.valid*.14f)/(1+.12f*c.err);
            float a=bound((t-.5f)*.175f);
            V v=mix(mix(c.vnear,c.vfar,a),mix(c.vshort,c.vlin,.55f+.4f*a),.73f*r);
            V pos=p.pos+v*float(t);
            float size=bound(1.35f*p.size,2.2f,7.f);
            float amp=p.high+.28f*c.growth+.06f*c.age;
            float den=sq(size)+sq(1.f+1.1f*t);
            float lk=(amp-160)*(.031f/(1+.04f*t))-.36f*log(den/(size*size));
            pred.push_back({pos,v,size,lk,.5f/den});
            p.pos=pos;
            field.bins[Field::zone(pos.y)*NG+Field::zone(pos.x)].push_back(field.peaks.size());
            field.peaks.push_back(p);
        }
    }
    template<class B>
    void build(const Lead::Sample&h,B&b)const{
        V p=h.pos;
        float best=-6,maxamp=0,total=0;
        float den4[4]={};int idx=-1;
        field.nearby(p,25+t*4,[&](const Peak&q,int i){
            auto&r=pred[i];float d=(p-q.pos).sq();
            float score=r.lk-d*r.inv;
            if(score>best){best=score;idx=i;}
            if(score<-9)return;
            total+=exp(score);
            maxamp=max(maxamp,q.high-sqrt(d)*4);
            for(int k=0;k<4;k++){
                float ar=q.area[k];
                float var=ar*.0795f+sq(1.1f*t+1);
                den4[k]+=ar/var*exp(-.5f*d/var);
            }
        });
        b.num(total>0?bound(144+log(total)*24,0,255):0,"echo");b.num(maxamp,"top");
        for(int k=0;k<4;k++)b.num(sqrt(den4[k])*70,"area");
        bool yes=idx>=0;
        Cell blank{};Pred empty{};
        auto &c=yes?tr.cells[idx]:blank;
        auto &r=yes?pred[idx]:empty;
        V delta=p-r.pos;
        V d=unit(delta,1.5f);
        const Peak&q=c.r;
        b.num(yes?144+best*24:0,"hit");
        b.num(q.high,"peak");b.num(q.top,"peak");b.num(q.sd*4,"peak");b.num(q.size*40,"size");
        for(int k=0;k<4;k++){
            b.num(sqrt(q.area[k])*12,"areaCur");b.num(sqrt(c.marea[k])*12,"areaHist");
        }
        b.num(c.age*20,"age");b.num(c.valid*19,"valid");b.num(c.err*40,"err");
        b.dif(c.growth,"growth",3);b.num(c.lo,"lo");b.num(c.top,"prevTop");
        b.num(c.avg[0],"avg");b.num(c.avg[1],"early");
        b.num(c.nearness*4,"nearest");b.num(c.isolated*.5f,"neighbor");
        b.num(length(q.shear)*255,"shear");
        b.dif(yes?dot(q.shear,V{d.x*d.x-d.y*d.y,2*d.x*d.y}):0,"align",128);
        for(int j=0;j<3;j++){
            b.num(c.maxslope[j],"sharpness");b.num(length(c.low[j])*2.5f,"axis");
            b.dif(yes?dot(c.low[j],d):0,"side",1.8f);
        }
        b.num(length(c.vnear-c.vlin)*60,"vdev");b.num(length(c.vfar-c.vlin)*60,"vdev");
        V a=p-q.pos;
        float dist=length(delta);
        b.num(yes?dist*8:255,"dist");b.num(yes?length(h.x-q.pos)*8:255,"distX");
        for(V v:{c.vnear,c.vfar,c.vshort,c.vlin}){
            float y=length(a-v*t);
            b.num(yes?y*8:255,"distalt");b.dif(yes?(y-dist)/(t+1):0,"ddev",62);
        }
    }
};
}
