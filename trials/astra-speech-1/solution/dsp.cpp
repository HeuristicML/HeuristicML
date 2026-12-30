#include <algorithm>
#include <cmath>
#include <cstring>
#include <cassert>
#include <utility>
#include <stdint.h>
#include <vector>
#include <complex>
#include <array>
using namespace std;
constexpr int NB=257, NF=192, NPC=10;
constexpr float df=8000.f/512, eps=1e-8f;
template<class T> inline T sqr(T a){return a*a;}
inline float clip(float v,float mx=1){return min(mx,max(0.f,v));}
inline float clp(float v,float mn,float mx){return min(mx,max(mn,v));}
inline int idx(int i,int n){return min(n-1,max(0,i));}
inline float lf(float v){return logf(1.e-7f+v);}

inline float f0(int i){return 56.25f*exp2f(i*(1.f/64));}
inline float hz(float bin){return bin*df;}
inline float gauss(float d){float v=max(0.f,1-d*d*(1.f/64));v*=v;v*=v;v*=v;v*=v;return v*v;}

struct Peak{float f, a, w, e, u, t;};
struct PitchScore{float s,w,e,odd,r;};
struct PitchFrame{
    float mx, level, W,E,U;
    int np;
    Peak peaks[NB/2+1];
    PitchScore score[NF];
    float ts[NF];
    int high;
    void analyze(const float *x){
        mx=*max_element(x+3,x+NB)+1.e-6f;
        float en=0;
        for(int j=2;j<NB;j++) en+=x[j]*x[j];
        level=sqrtf(en+1.e-11f);
        np=0;W=E=U=1.e-8f;
        for(int j=3;j<NB-1;j++) if(x[j]>=x[j-1] && x[j]>x[j+1] && x[j]>mx*.002f){
            float a=lf(x[j-1]),b=lf(x[j]),c=lf(x[j+1]);
            float r=(c-a)*.5f/max(1.e-6f,2*b-a-c);
            float h=x[j]*expf(.25f*(c-a)*r)/mx;
            float f=hz(j+r);
            float e=h*h,w=powf(h,.68f),u=sqrtf(h/(h+.06f));
            peaks[np++]={f,h,w,e,u,2*b-a-c};
            W+=w;E+=e;U+=u;
        }
        // Vectorize across the grid of potential fundamentals
        float F[NF],iv[NF],aa[NF]={},bb[NF]={},cc[NF]={},ee[NF]={},od[NF]={};
        for(int i=0;i<NF;i++){F[i]=f0(i);iv[i]=1/F[i];}
        for(int j=0;j<np;j++){
            const Peak p=peaks[j];
            float r=4.4f+.010f*p.f;
            for(int i=0;i<NF;i++){
                int k=max(1,int(p.f*iv[i]+.5f));
                float dev=(p.f-k*F[i])/r;
                float z=gauss(dev);
                float chance=min(.85f,2.45f*r*iv[i]);
                aa[i]+=p.w*z; bb[i]+=p.w*chance;
                cc[i]+=p.u*(z-chance);
                ee[i]+=p.e*z;
                od[i]+=(k&1)?p.w*z:0.f;
            }
        }
        float best=-10;
        for(int i=0;i<NF;i++){
            float a=aa[i],b=bb[i],c=cc[i],e=ee[i],odd=od[i];
            float d=.71f*(a-b)/W+.17f*(c/U)+.12f*(e/E);
            d+=.05f*min(1.f,3.f*odd/W);
            score[i]={d,a/W,e/E,odd/W,c/U};
            if(d>best) high=i,best=d;
        }
    }
};

const int PFMAX=120;
struct Candidate{
    int i; float s;
    bool operator<(const Candidate& c)const{return s>c.s;}
};
extern "C" int pitches(int n,const float*spec,float*props,float*feat){
    vector<PitchFrame> f(n);
    for(int t=0;t<n;t++) f[t].analyze(spec+t*NB);
    int nw=0;
    for(int t=0;t<n;t++){
        PitchFrame& a=f[t];
        // Temporally smoothed prominence of a slow ridge
        float pref[NF];
        for(int i=0;i<NF;i++){
            float m=0;
            for(int dt=-3;dt<=3;dt++){
                PitchFrame& b=f[idx(t+dt,n)];
                float v=-10;
                int w=abs(dt)+1;
                for(int k=max(i-w,0);k<=min(i+w,NF-1);k++)
                    v=max(v,b.score[k].s-.014f*abs(k-i));
                m+=v;
            }
            a.ts[i]=m/7;
            pref[i]=.56f*a.score[i].s+.44f*a.ts[i];
        }
        int im=max_element(pref,pref+NF)-pref;
        Candidate best[NF]; int nc=0;
        // residual votes after discounting the strongest f0
        float residual[NB/2+1]; float sw=0;
        float F=f0(im);
        for(int j=0;j<a.np;j++){
            const Peak& p=a.peaks[j];
            float v=p.f-F*max(1,int(p.f/F+.5f));
            float b=p.w*(.03f+min(1.f,sqr(v/(11+.014f*p.f))));
            residual[j]=b; sw+=b;
        }
        for(int i=0;i<NF;i++){
            int l=idx(i-1,NF),r=idx(i+1,NF);
            if((pref[i]>=pref[l] && pref[i]>=pref[r]) || (a.score[i].s>=a.score[l].s && a.score[i].s>=a.score[r].s)){
                float val=pref[i];
                float fi=f0(i),z=0;
                for(int j=0;j<a.np;j++){
                    const Peak& p=a.peaks[j];
                    int k=max(1,int(p.f/fi+.5f)); float u=4.4f+.01f*p.f;
                    z+=residual[j]*(gauss((p.f-fi*k)/u)-min(.85f,2.45f*u/fi));
                }
                best[nc++]={i,val+.38f*z/(sw+1.e-6f)};
            }
        }
        sort(best,best+nc);
        int k=0;int ids[NPC];
        for(int j=0;j<nc && k<NPC;j++){
            int i=best[j].i; bool skip=false;
            for(int h=0;h<k;h++) if(abs(ids[h]-i)<4) skip=true;
            if(!skip) ids[k++]=i;
        }
        for(int i=0;k<NPC;i+=8) ids[k++]=i;
        for(int q=0;q<NPC;q++){
            int i=ids[q];
            float* p=props+4*(t*NPC+q);
            const PitchScore& s=a.score[i];
            p[0]=f0(i); p[1]=s.s; p[2]=a.ts[i]; p[3]=a.level;
            if(!feat)continue;
            float* out=feat+PFMAX*(t*NPC+q); auto add=[&](float val){*out++=val;};
            float F=f0(i);
            int oi=(q==0?ids[1]:ids[0]); float other=f0(oi);
            add(F); add(q);add(s.s); add(s.w);add(s.e);add(s.odd);add(s.odd/(s.w+.01f));add(s.r);add(a.ts[i]);
            add(a.mx); add(a.level); add(a.W); add(a.E);add(a.U);add(a.np);
            add(pref[i]);add(s.s-a.ts[i]);add(s.s-a.score[oi].s);add(pref[i]-pref[oi]);add(a.ts[i]-a.ts[oi]);
            add(other);add(a.score[oi].s);add(a.score[oi].w);add(a.score[oi].e);add(a.ts[oi]);
            add(F/other); add(fabsf(F-other)); add(min(fabsf(F-other*2),fabsf(other-F*2)));
            for(int l: {-64,64}){
                float v=-.2f;
                for(int j=max(0,i+l-3);j<=min(NF-1,i+l+3);j++) v=max(v,pref[j]);
                add(v);add(pref[i]-v);
            }
            for(int dt:{-1,1}){
                for(int w:{1,3,7}){
                    const PitchFrame& b=f[idx(t+dt*w,n)];
                    int j1=max(0,i-2-w),j2=min(NF-1,i+2+w),bi=j1;
                    for(int j=j1+1;j<=j2;j++) if(b.score[j].s>b.score[bi].s) bi=j;
                    add(b.score[bi].s);add(b.score[i].s);add(b.score[bi].s-b.score[b.high].s);
                }
            }
            float harm[9]={},hd[6]={};
            float cnt=0,nz=0,own=0,oth=0,miss=0,cntmiss=0,both=0,odd=0,ene=0,ene2=0,low=0,high=0;
            for(int j=0;j<a.np;j++){
                const Peak& pk=a.peaks[j];
                int h=max(1,int(pk.f/F+.5f));
                float v=(pk.f-F*h)/(4.4f+.010f*pk.f),z=gauss(v);
                float u=gauss((pk.f-other*max(1,int(pk.f/other+.5f)))/(4.4f+.010f*pk.f));
                float p=pk.w*z*(1-u);
                if(h<10)harm[h-1]=max(harm[h-1],pk.a*z);
                if(h<7)hd[h-1]=max(hd[h-1],z);
                cnt+=z;nz+=z*(1-u);own+=p;oth+=pk.w*u*(1-z);
                both+=pk.w*z*u;miss+=pk.w*(1-u)*(1-z);cntmiss+=(1-u)*(1-z);
                odd+=(h%2)*p;ene+=pk.e*z*(1-u);ene2+=pk.e*(1-z)*(1-u);
                if(pk.f<750)low+=p;else high+=p;
            }
            for(auto v:harm) add(v);
            for(auto v:hd) add(v);
            add(cnt);add(nz);add(own);add(oth);add(miss);add(both);add(own/a.W);add(own/(own+miss+.02f));add(own/(nz+.01f));add(cntmiss);
            add(odd);add(odd/(own+.02f));add(ene);add(ene2);add(ene/(ene+ene2+.005f));add(own*a.mx);add(ene*sqr(a.mx));add(low);add(high);
            nw=out-(feat+PFMAX*(t*NPC+q)); assert(nw<=PFMAX);
        }
    }
    return nw;
}
inline float pitchdist(float a,float b){return fabsf(a-b)/max(a+b,1.e-5f)*2;}
extern "C" void cleanpitch(int n,const float*props,float*cf){
    float dp[NPC]={},next[NPC];vector<int>prev(n*NPC);
    for(int t=0;t<n;t++){
        const float* p=props+4*NPC*t;
        for(int a=0;a<NPC;a++){
            float v=-1.e8;
            if(t>0){
                for(int b=0;b<NPC;b++){
                    float d=pitchdist(p[4*a],p[4*(b-NPC)]);
                    float u=dp[b]-min(.38f,2.8f*d);
                    if(u>v)v=u,prev[NPC*t+a]=b;
                }
            }else v=0;
            float z=log2f(p[4*a]/160);
            next[a]=v+p[4*a+1]-.061f*z*z;
        }
        copy(next,next+NPC,dp);
    }
    int i=max_element(dp,dp+NPC)-dp;
    for(int t=n-1;t>=0;t--){
        const float* p=props+4*(NPC*t+i);
        cf[4*t]=p[0]; cf[4*t+1]=p[1]; cf[4*t+2]=p[2];cf[4*t+3]=p[3];
        i=prev[NPC*t+i];
    }
}
// Viterbi smoothing through unordered pairs of pitch hypotheses
inline float transition(float a,float b){
    if(min(a,b)==0)return (a+b)>0?1.1f:0.f;
    return min(2.5f,pitchdist(a,b)*26);
}
// Helpers for pitch-conditioned time-frequency analysis
using cx=complex<float>;
constexpr int MFMAX=139;
struct Harm{
    float f, u; // fundamental frequency, posterior
    float match, raw, dist, resid;
    void set(float v,float q,float b,float r){
        f=v; u=q;
        if(f<=0){match=raw=0; dist=resid=6;return;}
        int k=max(1,int(b/f+.5f));
        float a=b-k*f;
        raw=gauss(a/(19+.011f*b)); dist=a/(21+.011f*b);
        int m=max(1,int(r/f+.5f));
        resid=(r-m*f)/(7+.012f*r);
        match=gauss(resid);
    }
    float h()const{return (.20f*raw+.80f*match);}
};
struct Stats{
    float en,amp,good[2],exc[2],al[2],unexpl,other;
    void put(float a,float h,float g){
        float e=a*a;
        en+=e; amp+=a;
        good[0]+=h*e;good[1]+=g*e;exc[0]+=h*(1-g)*e;exc[1]+=g*(1-h)*e;
        al[0]+=a*h*(1-g);al[1]+=a*g*(1-h);
        unexpl+=e*(1-h)*(1-g);other+=a*(1-h)*(1-g);
    }
    Stats operator-(const Stats& o)const{
        Stats r;
        r.en=en-o.en;r.amp=amp-o.amp;
        r.unexpl=unexpl-o.unexpl;r.other=other-o.other;
        for(int i=0;i<2;i++){
            r.exc[i]=exc[i]-o.exc[i];r.good[i]=good[i]-o.good[i];r.al[i]=al[i]-o.al[i];
        }
        return r;
    }
    float ratio()const{return (exc[0]-exc[1])/max(1.e-7f,en);}
};
struct TF{
    float a, re, tr;
    Harm h[2];
    float z()const{return h[0].h()-h[1].h();}
};
struct TFFrame{
    TF z[NB];
    Stats pref[NB+1];
    const float *f0;
    void init(const cx*x,const cx*d,const cx*tr,const float *pitch){
        f0=pitch;
        Stats s={};pref[0]=s;
        for(int j=0;j<NB;j++){
            TF& t=z[j];
            float e=norm(x[j]); t.a=sqrtf(e+1.e-10f);
            cx v=conj(x[j])/(e+1.e-9f);
            t.re=clp(imag(v*d[j]),-2.8f,2.8f);t.tr=clp(real(v*tr[j]),-2.f,2.f);
            float r=hz(j+t.re);
            for(int l=0;l<2;l++)t.h[l].set(pitch[4*l],pitch[4*l+1],hz(j),r);
            s.put(t.a,t.h[0].h(),t.h[1].h());
            pref[j+1]=s;
        }
    }
    Stats range(int j,int w)const{
        return pref[min(NB,j+w+1)]-pref[max(0,j-w)];
    }
};
// Pitch and spectrum based features. rows can be sampled sparsely.
extern "C" int tf_feats(int n,const cx*x,const cx*d,const cx*tr,const float*pitch,int nr,const int*idxs,float*feat){
    vector<TFFrame> a(n);
    for(int t=0;t<n;t++) a[t].init(x+t*NB,d+t*NB,tr+t*NB,pitch+8*t);
    int sz=0;
    for(int m=0;m<nr;m++){
        int t=idxs[m]/NB,j=idxs[m]%NB;
        float* out=feat+m*MFMAX;auto add=[&](float v){*out++=v;};
        auto& frame=a[t];auto& z=frame.z[j];
        const Stats& b=frame.pref[NB];
        auto near=frame.range(j,6+int(j*.06f));
        auto wide=frame.range(j,18+int(j*.085f));
        float e=sqr(z.a),g=1/(b.en+eps),l=1/max(1.e-6f,near.en);
        add(j);add(z.a);add(abs(z.re));add(z.re);add(z.tr);add(abs(z.tr));
        add(e*l);add(e*g);add(b.en);add(b.amp);add(near.en);add(near.en*g);add(near.amp);add(wide.en*g);
        add(b.unexpl*g);add(b.other/(b.amp+eps));add(b.other);add(near.unexpl*l);
        for(int o:{-2,2,-4,4}){
            auto& u=frame.z[idx(j+o,NB)];add(u.a/z.a);add(abs(u.re-z.re+o));
        }
        auto& h=z.h;
        for(int s=0;s<2;s++){
            Harm v=h[s];
            add(v.f);add(v.u);add(frame.f0[4*s+2]);add(frame.f0[4*s+3]);
            add(v.match);add(v.raw);add(abs(v.dist));add(abs(v.resid));add(v.resid);
            add(hz(j)/max(1.f,v.f));add(b.good[s]*g);add(b.exc[s]*g);add(b.exc[s]);add(b.al[s]);add(b.al[s]/(b.amp+eps));
            add(near.good[s]*l);add(near.exc[s]*l);add(near.exc[s]);add(wide.exc[s]/max(1.e-6f,wide.en));add(wide.al[s]/max(1.e-6f,wide.amp));
            for(int o:{-1,1}){
                auto& u=frame.z[idx(j+o*int(v.f/df+.5f),NB)];add(u.a/z.a); add(u.h[s].h());
            }
        }
        add(z.z());add(h[0].raw-h[1].raw);add(abs(h[0].resid)-abs(h[1].resid));
        add((h[0].h()+.04f)/(h[1].h()+.04f));add(h[0].u-h[1].u);
        add(b.ratio());add((b.exc[0]+eps)/(b.exc[1]+eps));add((b.al[0]+eps)/(b.al[1]+eps));
        add(near.ratio());add((near.exc[0]+eps)/max(1.e-7f,near.exc[1]));add(wide.ratio());
        add((near.al[0]+eps)/max(1.e-7f,near.al[1]));add((wide.al[0]+eps)/max(1.e-7f,wide.al[1]));
        // Nearby frames: approximate pitch track correspondence by f0 matching
        float wa=0,fm=0,gm=0,bm=0,m0=0,m1=0,d0=0,d1=0;
        for(int o:{-1,1,-2,2,-4,4}){
            const auto& r=a[idx(t+o,n)]; const TF& u=r.z[j];
            float c0=transition(r.f0[0],h[0].f)+transition(r.f0[4],h[1].f);
            float c1=transition(r.f0[0],h[1].f)+transition(r.f0[4],h[0].f);
            int s=c0>c1; float sg=1-2*s;
            float w=(.1f+min(.9f,abs(c0-c1)))/(1+abs(o)*.28f);
            float amp=u.a/z.a;
            float m=w*min(1.8f,amp);
            float rr=r.range(j,9).ratio()*sg;
            fm+=m*u.z()*sg; gm+=m*rr; bm+=m*r.pref[NB].ratio()*sg;wa+=m;
            m0+=m*u.h[s].h();m1+=m*u.h[1-s].h();d0+=w*r.f0[4*s+1];d1+=w*r.f0[5-4*s];
            add(amp);add(u.z()*sg);add(rr);add(c0-c1);
            if(abs(o)<3){add(u.h[s].h());add(u.h[1-s].h());add(r.f0[4*s+1]);add(r.f0[5-4*s]);}
        }
        add(wa);add(fm);add(gm);add(bm);add(fm/(wa+.01f));add(gm/(wa+.01f));add(bm/(wa+.01f));
        add(m0);add(m1);add(m0/(m1+.05f));add(d0);add(d1);
        sz=out-(feat+m*MFMAX);assert(sz<=MFMAX);
    }
    return sz;
}

constexpr int MEL=32;
constexpr int DEC=86;
struct Slot{
    float f,q,strength,db,r,low,hi,centroid,flat;
    float a[DEC], mel[MEL],smel[MEL];
};
struct PairFrame{
    Slot h[2];
    float pw[DEC],sign[DEC],db,dc,pur;
};
template<int D> static void unit(float (&x)[D]){
    float n=1.e-12f;for(float a:x)n+=a*a;
    n=1/sqrtf(n);for(float& v:x)v*=n;
}
template<int D> static float dot(const float (&x)[D],const float (&y)[D]){
    float v=0;for(int j=0;j<D;j++)v+=x[j]*y[j];return v;
}
struct Builder{
    float* start,*p;
    Builder(float*x):start(x),p(x){}
    void add(float val){*p++=val;}
    void matrix(float s,float u,float v,float t,bool mix=true){
        add(s);add(u);add(v);add(t);add((s+t)-(u+v));
        if(mix){add(max(s,t)-max(u,v));add(s-max(u,v));add(min(s,t)-min(u,v));}
    }
    int size()const{return p-start;}
};
constexpr int PAIR=192;
extern "C" int pair_feats(int n,const cx*x,const float*mask,const float*pit,int nr,const int*ix,const int*iy,float*feat){
    vector<PairFrame> y(n);
    int bin[NB];
    for(int j=0;j<NB;j++)bin[j]=idx(int(logf(1+hz(j)/600)*MEL/logf(1+4000.f/600)),MEL);
    for(int t=0;t<n;t++){
        PairFrame& u=y[t];float tot=0;
        for(int j=0;j<NB;j++){
            float e=norm(x[t*NB+j]),m=clp(1.28f*mask[t*NB+j],-1,1);
            tot+=e; u.pw[j/3]+=e;u.sign[j/3]+=e*m;u.dc+=e*m;u.pur+=e*m*m;
        }
        for(int j=0;j<DEC;j++){
            u.pw[j]=sqrtf(u.pw[j]+eps);u.sign[j]/=u.pw[j];
        }
        u.dc/=(tot+eps);u.pur/=(tot+eps);u.db=lf(tot);
        for(int s=0;s<2;s++){
            Slot& a=u.h[s];
            a.f=pit[8*t+4*s];a.q=pit[8*t+4*s+1];a.strength=pit[8*t+4*s+2];
            float en=1.e-8f;
            for(int j=0;j<NB;j++){
                float e=norm(x[t*NB+j])*sqr(clip(.5f+(s==0?.66f:-.66f)*mask[t*NB+j]));
                en+=e; a.a[j/3]+=e; a.mel[bin[j]]+=e; a.centroid+=e*j;
                if(j<20)a.low+=e;
                if(j>80)a.hi+=e;
            }
            a.r=en/(tot+eps);a.db=lf(en);a.centroid/=en; a.hi/=en;a.low/=en;
            for(float& b:a.a){b=sqrtf(b);a.flat+=b;}
            a.flat/=sqrtf(en);
            for(float& b:a.mel)b=powf(b/en+.0001f,.25f);
            unit(a.a);unit(a.mel);
        }
    }
    for(int t=0;t<n;t++)for(int s=0;s<2;s++){
        Slot& a=y[t].h[s];
        for(int j=max(0,t-4);j<=min(n-1,t+4);j++){
            Slot& b=y[j].h[transition(a.f,y[j].h[0].f)>transition(a.f,y[j].h[1].f)?1:0];
            float w=max(.1f,1-.5f*transition(a.f,b.f));
            for(int k=0;k<MEL;k++)a.smel[k]+=w*b.mel[k];
        }
        unit(a.smel);
    }
    int count=0;
    for(int m=0;m<nr;m++){
        int t=ix[m],r=iy[m];
        auto& a=y[t];auto& b=y[r];
        auto& s=a.h;auto& u=b.h;
        Builder g(feat+m*PAIR);
        g.add(abs(t-r));g.add(a.dc);g.add(b.dc);g.add(a.dc*b.dc);g.add(a.pur);g.add(b.pur);
        g.add(a.db);g.add(b.db);g.add(min(a.db,b.db));g.add(a.db-b.db);
        for(Slot* v:{s,u}){
            for(int i=0;i<2;i++){
                g.add(v[i].f);g.add(v[i].q);g.add(v[i].strength);g.add(v[i].db);g.add(v[i].r);g.add(v[i].low);g.add(v[i].hi);g.add(v[i].centroid);g.add(v[i].flat);
            }
            g.add(v[0].f-v[1].f);g.add(v[0].db-v[1].db);
        }
        g.add((s[0].f-s[1].f)*(u[0].f-u[1].f));
        g.add((s[0].db-s[1].db)*(u[0].db-u[1].db));
        g.add(min(s[0].q,u[0].q));g.add(min(s[1].q,u[1].q));
        g.add(min(s[0].f,u[0].f));g.add(max(s[0].f,u[0].f));
        float pw=dot(a.pw,b.pw)+eps;
        g.add(dot(a.sign,b.sign)/pw);g.add(dot(a.sign,b.sign)/sqrtf(dot(a.sign,a.sign)*dot(b.sign,b.sign)+eps));
        g.add(dot(a.sign,b.pw)/pw);g.add(dot(a.pw,b.sign)/pw);g.add(pw/sqrtf(dot(a.pw,a.pw)*dot(b.pw,b.pw)+eps));
        auto matrix=[&](auto f,bool mix=true){g.matrix(f(s[0],u[0]),f(s[0],u[1]),f(s[1],u[0]),f(s[1],u[1]),mix);};
        matrix([](const Slot& v,const Slot& w){return abs(v.f-w.f);});
        matrix([](const Slot& v,const Slot& w){return v.f>0 && w.f>0?.5f*abs(v.f-w.f)/(v.f+w.f):1;});
        matrix([](const Slot& v,const Slot& w){return transition(v.f,w.f);});
        matrix([](const Slot& v,const Slot& w){return v.q*w.q*gauss(pitchdist(v.f+1,w.f+1)*10);});
        matrix([](const Slot& v,const Slot& w){return abs(v.db-w.db);});
        matrix([](const Slot& v,const Slot& w){return dot(v.a,w.a);});
        matrix([](const Slot& v,const Slot& w){return dot(v.mel,w.mel);});
        matrix([](const Slot& v,const Slot& w){return dot(v.smel,w.smel);});
        matrix([](const Slot& v,const Slot& w){return sqrtf(v.r*w.r)*dot(v.a,w.a);});
        matrix([](const Slot& v,const Slot& w){return abs(v.centroid-w.centroid);},false);
        matrix([](const Slot& v,const Slot& w){return abs(v.hi-w.hi);},false);
        matrix([](const Slot& v,const Slot& w){return abs(v.low-w.low);},false);
        matrix([](const Slot& v,const Slot& w){return abs(v.flat-w.flat);},false);
        count=g.size();assert(count<=PAIR);
    }
    return count;
}
// A short-range binary Markov random field; exact moments by finite-state DP
extern "C" void chain7(int n,int k,const float*pairpot,const float*field,float*corr,float*out){
    constexpr int S=128;
    using V=array<float,S>;
    vector<V>alpha(n),beta(n),tp(n),tm(n);
    for(int t=1;t<n;t++){
        for(int i=0;i<S;i++){
            float h=field?field[t]:0;
            for(int j=0;j<7 && t>j;j++)h+=pairpot[t*7+j]*((i>>j&1)?1:-1);
            tp[t][i]=expf(h);tm[t][i]=expf(-h);
        }
    }
    for(int j=0;j<S;j++)beta[n-1][j]=1;
    for(int t=n-1;t>0;t--){
        float b=0;
        for(int i=0;i<S;i++){
            int j=i*2%S;
            float a=tp[t][i]*beta[t][j+1],c=tm[t][i]*beta[t][j];
            beta[t-1][i]=a+c;b+=a+c;
            tp[t][i]=a/(a+c+1.e-30f);tm[t][i]=c/(a+c+1.e-30f);
        }
        for(int i=0;i<S;i++)beta[t-1][i]/=b;
    }
    float u=0;
    for(int i=0;i<S;i++){
        alpha[0][i]=beta[0][i]*(field?expf(field[0]*(i%2?1:-1)):1);
        u+=alpha[0][i];
    }
    for(int i=0;i<S;i++)alpha[0][i]/=u;
    for(int t=0;t<n;t++){
        if(t){
            for(int i=0;i<S;i++){
                int j=i*2%S;
                alpha[t][j+1]+=alpha[t-1][i]*tp[t][i];
                alpha[t][j]+=alpha[t-1][i]*tm[t][i];
            }
            float a=0;for(float q:alpha[t])a+=q;
            for(float& q:alpha[t])q/=a;
        }
        V x;float s=0;
        for(int i=0;i<S;i++){x[i]=alpha[t][i]*(i%2?1:-1);s+=x[i];}
        if(out)out[t]=s;
        if(corr){
            corr[t*(2*k+1)+k]=1;
            for(int t1=t+1;t1<=min(n-1,t+k);t1++){
                V y={};
                for(int i=0;i<S;i++){
                    int j=i*2%S;
                    y[j+1]+=x[i]*tp[t1][i];y[j]+=x[i]*tm[t1][i];
                }
                x=y; float h=0;
                for(int i=0;i<S;i++)h+=x[i]*(i%2?1:-1);
                corr[t*(2*k+1)+k+t1-t]=h; corr[t1*(2*k+1)+k+t-t1]=h;
            }
        }
    }
}

constexpr float pi=3.14159265359f;
inline cx polar1(float turns){return cx(cosf(2*pi*turns),sinf(2*pi*turns));}
inline float dot(const cx a,const cx b){return real(a)*real(b)+imag(a)*imag(b);}
// Extra pitch features: coherence after demodulation at candidate chirp rates.
struct Chirp{
    float energy,powsum,exclusive,even,odd,low,high,ampsum,score,coh,cross,emax,narrow;
};
extern "C" int chirp_feats(int n,const cx*x,const float*props,float*out){
    constexpr int K=24;
    vector<cx> c(n*NB+1);
    cx rr[NB];for(int j=0;j<NB;j++)rr[j]=polar1(j*160.f/512);
    for(int t=0;t<n;t++)for(int j=0;j<NB;j++)c[t*NB+j]=x[t*NB+j]*rr[j];
    int size=0;
    for(int t=0;t<n;t++){
        const float *p=props+t*4*NPC;
        float level=p[3]+1.e-6f,iv=1/level;
        float ivs[7];for(int a=-3;a<=3;a++)ivs[a+3]=min(iv*1.7f,1.f/(props[idx(t+a,n)*4*NPC+3]+1.e-6f));
        for(int i=0;i<NPC;i++){
            float f=p[i*4],o=i==0?p[4]:p[0];
            int nh=min(K,int(3400/f));
            float vote[K+1];
            for(int k=1;k<=nh;k++) vote[k]=1-gauss((k*f-o*max(1,int(k*f/o+.5f)))/(10+.012f*k*f));
            float best=-1.e8f,ss[5];Chirp z={};int rate=0;
            float amp[8]={},co[8]={},phase[8]={};
            for(int slope=-2;slope<=2;slope++){
                // running phase-corrected sums
                float d=.019f*slope;
                cx accum[K+1]={},mid[K+1]={};float mag[K+1]={},ab[K+1]={};
                for(int a=-3;a<=3;a++){
                    float bin=f*(1+a*d)/df, w=1-.12f*abs(a);
                    cx r=polar1(-f*.01f*a*(1+.5f*a*d));cx s=r;
                    const cx* v=&c[idx(t+a,n)*NB];
                    float g=ivs[a+3]*w;
                    for(int k=1;k<=nh;k++){
                        float u=k*bin; int j=idx(int(u),NB-1); cx b=(v[j]+(v[j+1]-v[j])*(u-j))*g;
                        if(a==0)mid[k]=b;
                        accum[k]+=s*b;mag[k]+=abs(b);ab[k]+=norm(b);s*=r;
                    }
                }
                Chirp h={};
                for(int k=1;k<=nh;k++){
                    cx b=accum[k];float val=abs(b),m=abs(mid[k]);
                    float a=val/(mag[k]+.025f);
                    float y=(dot(b,mid[k]))/(m*mag[k]+.00015f);
                    float w=min(1.f,sqrtf(max(0.f,m*5)));
                    float g=w*(a-.45f+.4f*y);
                    h.energy+=val*val;h.powsum+=ab[k];h.ampsum+=val;
                    h.score+=g;h.coh+=a;h.cross+=y;h.exclusive+=g*vote[k];h.emax=max(h.emax,val);
                    h.even+=(1-k%2)*g;h.odd+=(k%2)*g;
                    if(k*f<800)h.low+=g;else h.high+=g;
                    h.narrow+=a*(val-mag[k]*.5f);
                }
                ss[slope+2]=h.score;
                float mass=h.score+.3f*h.ampsum-.23f*abs(slope);
                if(mass>best){
                    best=mass;rate=slope;z=h;
                    for(int j=0;j<8 && j<nh;j++){
                        amp[j]=abs(accum[j+1]);co[j]=amp[j]/(mag[j+1]+.005f);
                        phase[j]=dot(accum[j+1],mid[j+1])/(abs(mid[j+1])*mag[j+1]+.0003f);
                    }
                }
            }
            Builder g(out+(NPC*t+i)*56);
            g.add(rate);g.add(abs(rate));g.add(best);g.add(best/sqrtf(float(nh)));
            g.add(z.score);g.add(z.energy);g.add(z.ampsum);g.add(z.powsum);g.add(z.energy/(z.powsum+.005f));
            g.add(z.score/nh);g.add(z.coh/nh);g.add(z.cross/nh);g.add(z.odd);g.add(z.even);g.add(z.low);g.add(z.high);g.add(z.exclusive);g.add(z.narrow);g.add(z.emax);
            for(float v:ss)g.add(v);
            for(float v:amp)g.add(v);
            for(float v:co)g.add(v);
            for(float v:phase)g.add(v);
            size=g.size();assert(size<=56);
        }
    }
    return size;
}

#include "refine.cpp"

#include "near.cpp"

#include "joint.cpp"



#include "phase.cpp"

#include "post.cpp"

#include "hrec.cpp"
