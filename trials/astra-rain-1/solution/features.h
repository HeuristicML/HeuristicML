#pragma once
#include "extra.h"
struct Atmos {
    Pyr<8> cur;
    Pyr<8> hist[13];
    const Measure &s,&m,&l,&vc,&vw,&vg,&va;
    Atmos(const u8*a,const Motion&motion,const More&more):s(motion.small),m(motion.mid),l(motion.large),
            vc(more.cell),vw(more.wave),vg(more.storm),va(more.advect){
        cur.init(a+S*12);
        for(int t:{1,2,3,5,8,12})hist[t].init(a+(12-t)*S);
    }
};
inline V mix(V a,V b,float w){return a*(1-w)+b*w;}
inline V unit(V a,float scale){return a/sqrt(a.sq()+scale*scale);}
struct Lead {
    const Atmos &a;
    float t,blend,slow,sig;
    Width w,wsmall,wbig;
    Lead(const Atmos&a,int t):a(a),t(t),blend(bound((t-.7f)*.193f)),slow(bound(t*.069f)),sig(.61f+.88f*t),w(sig),wsmall(sig*.54f),wbig(sig*1.94f){}
    struct Sample {
        V pos,vm,vs,x;
        Stats z;
    };
    V storm(V v,Mi i)const{
        return mix(v,i.v(a.vg)+(i.v(a.vw)-i.v(a.va))*.14f,blend);
    }
    // Backtrace with different time dependences of the motion in
    // stratiform and convective echoes. p is in the output frame;
    // x is in the most recent input, at t frames before the forecast.
    inline Sample first(V p)const{
        V vl=vel(p,a.l);
        V vm=vel(p-vl*(.66f*t),a.m);
        Mi o(p-vm*(.935f*t));
        V u0=mix(o.v(a.s),vm,.32f);
        auto res=a.cur.at(4,p-u0*t);
        float heavy=bound((res[0]+.98f*res.sd()-86.f)/70.f);
        V light=mix(u0,o.v(a.vw),slow);
        V admix=mix(o.v(a.s),o.v(a.vc),.55f);
        V u1=storm(admix,o);
        Mi q(p-u1*(.94f*t));
        V large=storm(admix,q);
        u1=mix(u1,large,.61f);
        V u=mix(light,u1,heavy);
        V x=p-u*t;
        return {p,vm,u0,x,a.cur.at(w,x)};
    }
    // Concentrate estimation on the high tail, based strictly on input
    // features, not on verifications.
    inline float rate(const Stats&z)const{
        float r=z[0]+z.sd()*.52f;
        return r<7?.002f:r<44?.011f:r<92?.021f:r<122?.044f:r<146?.087f:r<165?.14f:r<185?.25f:r<205?.46f:.76f;
    }
    template<class AD>
    void build(const Sample&h,AD&b)const{
        V p=h.pos,x=h.x;
        b.num(t,"t");
        auto z=h.z;
        auto zs=a.cur.at(wsmall,x),zb=a.cur.at(wbig,x);
        b.info(z,"z");b.info(zs,"zs");b.info(zb,"zb");
        b.dif(zs[0]-zb[0],"dzs",2);
        Stats sc[7];
        b.num(a.cur.at(0,x)[0],"x");
        const char* levels[]={"raw","1.5","3","7","14","27","55"};
        for(int l=1;l<=6;l++){
            sc[l]=a.cur.at(l,x);Stats f=sc[l];
            if(l==2 || l==4 || l==5)b.info(f,levels[l]);
            else b.info2(Vec<2>{f[0],f[1]},levels[l]);
        }
        // alternative trajectories
        Mi o(x);
        V v=o.v(a.s),vm=o.v(a.m),vl=o.v(a.l);
        V cel=o.v(a.vc),adv=o.v(a.va),wv=o.v(a.vw),st=o.v(a.vg);
        V mean=(p-x)/t;
        V dir=unit(mean,.25f);
        V rel=st-adv;
        b.num(length(mean)*15,"speed");
        b.num(length(v-vm)*60,"s-m");b.num(length(vm-vl)*60,"m-l");
        b.num(length(v-adv)*60,"s-a");b.num(length(rel)*50,"g-a");b.num(length(st-wv)*70,"g-w");
        b.dif(dot(v-adv,dir),"s-aDir",40);b.dif(dot(rel,dir),"g-aDir",35);
        b.num(o.q(a.s)*255,"match");b.num(o.q(a.m)*255,"matchM");b.num(o.q(a.l)*255,"matchL");
        b.num(o.q(a.vc)*255,"matchC");b.num(o.q(a.vw)*255,"matchW");b.num(o.q(a.vg)*255,"matchG");b.num(o.q(a.va)*255,"matchA");
        b.dif(edge(x),"edge",2);b.num(edge(p),"edgeP");
        auto alt=[&](V v1,const char*n){V y=p-v1*t;float val=a.cur.at(w,y)[0];b.num(val,n);b.dif(val-z[0],n,2.f);};
        alt(h.vs,"altS");alt(h.vm,"altM");alt(vl,"altL");alt(wv,"altW");alt(st,"altG");alt(adv,"altA");alt(cel,"altC");
        // motion field deformation
        for(auto k:{12.f,32.f}){
            auto&m=k<16?a.s:a.vg;
            V dx=vel(x+V{k,0},m)-vel(x-V{k,0},m);
            V dy=vel(x+V{0,k},m)-vel(x-V{0,k},m);
            b.dif(dx.x+dy.y,"div",24);
            b.dif(dx.y-dy.x,"curl",24);
            b.num(sqrt(sq(dx.x-dy.y)+sq(dx.y+dy.x))*33,"shear");
        }
        // Temporal history: in co-moving coordinates
        const char *hname[]={"","h1","h2","h3","","h5","","","h8","","","","h12"};
        Stats sm{},sm7{},sm27{},s0{},s1{};
        float sm2=0,s72=0,minz=255,maxz=0;
        for(int j:{1,2,3,5,8,12}){
            const char*name=hname[j];
            V u=x-mix(v,mix(wv,st,.65f),bound((j-1)*.235f))*j;
            auto f=a.hist[j].at(w,u); auto r=a.hist[j].at(3,u);auto q=a.hist[j].at(5,u);
            b.num(f[0],name);
            if(j<=3){b.dif(z[0]-f[0],"dZ",1.5f);b.num(f.sd()*3,"sdZ");b.num(r.sd()*3,"sd7");}
            b.num(r[0],name);b.num(q[0],name);
            sm=sm+f;sm7=sm7+r;sm27=sm27+q;
            sm2+=sq(f[0]);s72+=sq(r[0]);minz=min(minz,f[0]);maxz=max(maxz,f[0]);
            (j<=3?s0:s1)=(j<=3?s0:s1)+f;
        }
        sm=sm*(1/6.f);sm7=sm7*(1/6.f);sm27=sm27*(1/6.f);
        b.info(sm,"h");b.dif(z[0]-sm[0],"dzH");
        b.dif(sc[3][0]-sm7[0],"d7",1.5f);
        b.dif(sc[5][0]-sm27[0],"d27",2);
        b.dif((s0[0]-s1[0])/3,"dh");b.num(s0[0]/3,"hZ3");b.num(s1[0]/3,"hZ5p");
        b.num(sqrt(max(0.f,sm2/6-sq(sm[0])))*3,"sdt");b.num(sqrt(max(0.f,s72/6-sq(sm7[0])))*3,"sdt7");
        b.num(minz,"minZ");b.num(maxz,"maxZ");
        for(int k:{4,5,6,7}){b.num(mag(sm7[k]),"t7");b.num(mag(sm27[k]),"t27");}
        b.dif(sc[3].sd()-sm7.sd(),"dsd7",3);b.dif(sc[5].sd()-sm27.sd(),"dsd27",3);
        // Eulerian neighbourhood
        b.num(a.cur.at(w,p)[0],"persist");b.num(a.cur.at(4,p)[0],"persist14");
        b.num(a.hist[5].at(4,p)[0],"persistH");
        // Spatial shape and gradient features. Compute directional differences at several scales.
        V grad{},g3{};
        for(int j:{-1,3,4,5,6}){
            float d=(j==-1?sig:sigmas[j])*1.14f;
            auto val=[&](V y){return j==-1?a.cur.at(w,y)[0]:a.cur.at(j,y)[0];};
            float u=val(x+V{d,0}),v=val(x-V{d,0}),r=val(x+V{0,d}),s=val(x-V{0,d});
            V g{.5f*(u-v),.5f*(r-s)};
            if(j==-1)grad=g;
            if(j==3)g3=g;
            b.num(length(g)*3,"slope");
            b.dif(dot(g,dir),"front",2.6f);b.dif(dot(g,perp(dir)),"side",2.6f);
            if(j>=3){
                b.dif(g.x,"gx",2.6f);b.dif(g.y,"gy",2.6f);
                b.dif(dot(grad,unit(g,5)),"slopeRad",2.5f);
                b.dif(dot(g,unit(grad,5)),"gSlope",2.5f);
            }
            if(j<=4){
                b.dif(dot(g,unit(rel,.6f)),"gradProp",2.5f);
                b.dif(dot(g,unit(vl-vm,.4f)),"gradVel",2.5f);
            }
        }
        b.dif(dot(g3,unit(rel,.3f)),"g3A",2.5f);
    }
};
