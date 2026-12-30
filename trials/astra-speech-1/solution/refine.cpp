// Context dependent time-frequency estimation for the last reconstruction.
struct Cell{
    float e; // mixture energy
    float v; // real part of the complex difference ratio
    float i;
};
struct Box{
    double e,g,u; // mixture energy, mixture-difference covariance, estimated difference energy
    float ratio(float s)const{return s*g/(e+1.e-9);}
    float purity()const{return u/(e+1.e-9);}
    Box operator-(Box b) const{return {e-b.e,g-b.g,u-b.u};}
    Box operator+(Box b) const{return {e+b.e,g+b.g,u+b.u};}
};
struct RefFrame{
    Cell z[NB];
    Box pref[NB+1];
    float sg;
};
struct RefData{
    int n;
    vector<RefFrame> y;
    vector<TFFrame> f;
    const float* p;
    RefData(int n0,const cx*x,const cx*d,const cx*time,const cx*diff,const float*pitch,const float*conf):n(n0),y(n+1),f(n),p(pitch){
        for(int t=0;t<n;t++){
            auto&v=y[t];
            f[t].init(x+t*NB,d+t*NB,time+t*NB,p+8*t);
            v.sg=conf[t]<0?-1:1;
            Box b={};
            for(int j=0;j<NB;j++){
                int i=t*NB+j;
                float e=norm(x[i]);
                cx u=diff[i]*conj(x[i]);
                v.z[j]={e,real(u)/(e+1.e-10f),imag(u)/(e+1.e-10f)};
                b=b+Box{e,real(u),norm(diff[i])};
                y[t+1].pref[j+1]=b+y[t].pref[j+1];
            }
        }
    }
    Box box(int t0,int t1,int j0,int j1)const{
        if(t0>=n || t1<0)return Box{};
        auto a=y[max(0,t0)].pref;auto b=y[min(n,t1+1)].pref;
        int l=max(0,j0),h=min(NB,j1+1);
        return (b[h]-a[h])-(b[l]-a[l]);
    }
    int match(int t,int j,float center)const{
        auto& a=f[t];
        int k=idx(int(center+.5f),NB);
        float best=-1;
        for(int u=max(0,k-2);u<=min(NB-1,k+2);u++){
            auto& v=a.z[u]; float r=u+v.re;
            float z=v.a/(1+.7f*sqr(center-r)+.4f*sqr(center-u));
            if(z>best)best=z,j=u;
        }
        return j;
    }
};
struct WindowPitch{
    float weight,mean,nearmean,nearweight;
};
constexpr int RFMAX=425;
extern "C" int ref_feats(int n,const cx*x,const cx*d,const cx*time,const cx*diff,const float*pitch,const float*mask,const float*conf,int nr,const int*ix,float*feat){
    RefData a(n,x,d,time,diff,pitch,conf);
    WindowPitch overall[2]={};
    vector<array<WindowPitch,2>> local(n);
    for(int t=0;t<n;t++){
        auto* h=pitch+t*8;
        for(int s=0;s<2;s++){
            int q=(s+(conf[t]<0))%2;float v=h[4*s];
            if(v==0)continue;
            float w=h[4*s+1]*abs(conf[t]);
            overall[q].weight+=w; overall[q].mean+=w*v;
            for(int r=max(t-18,0);r<=min(n-1,t+18);r++){
                if(t==r)continue;
                float x=w/(1+.04f*sqr(float(t-r)));
                local[r][q].weight+=w;
                local[r][q].mean+=w*v;
            }
        }
    }
    int count=0;
    for(int k=0;k<nr;k++){
        int id=ix[k],t=id/NB,j=id%NB;
        Builder g(feat+k*RFMAX);
        auto& f=a.f[t];auto& r=f.z[j];auto& b=f.pref[NB];
        auto& y=a.y[t];float sg=y.sg;auto& u=y.z[j];
        auto add=[&](float v){g.add(v);};
        float v=u.v*sg,im=u.i*sg, m=mask[id], q=abs(conf[t]);
        float dc=sg*conf[t]*m;
        add(j);add(r.a);add(r.re);add(abs(r.re));add(r.tr);add(abs(r.tr));
        add(q);add(m);add(abs(m));add(dc);add(abs(dc));
        add(v);add(abs(v));add(im);add(abs(im));add(v-dc);add(abs(v-dc));
        add(norm(x[id]+diff[id]*sg));add(norm(x[id]-diff[id]*sg));
        float c=(norm(x[id])+norm(diff[id])+eps);
        add(dot(x[id],diff[id])*sg/c);
        // harmonic compatibility at the measured instantaneous frequency
        for(int s=0;s<2;s++){
            auto h=r.h[s];
            add(h.f);add(h.u);add(h.match);add(h.raw);add(h.resid);add(abs(h.resid));add(h.dist);
            add(hz(j)/max(h.f,1.f));add(b.good[s]/(b.en+eps));add(b.exc[s]/(b.en+eps));
            add(b.al[s]);
            int l=(sg<0)^s;
            auto p=overall[l],p2=local[t][l];
            float mu=(p.mean+30)/(p.weight+.2f),nu=(p2.mean+20)/(p2.weight+.13f);
            add(mu);add(abs(mu-h.f));add(p.weight/n);add(nu);add(p2.weight); add(abs(nu-h.f));
            float ff=max(1.f,nu);
            add(abs(hz(j+r.re)/ff-max(1.f,roundf(hz(j+r.re)/ff))));
            for(int a1:{-1,1}){
                int i=idx(int(j+.5f+a1*h.f/df),NB);
                add(y.z[i].v*sg);add(y.z[i].e/(u.e+eps));
            }
        }
        add(r.z());add(r.h[0].raw-r.h[1].raw);add(b.ratio());add(b.unexpl/(b.en+eps));
        float f1=r.h[0].f,f2=r.h[1].f;
        float h1=f1*max(1.f,roundf(hz(j)/max(1.f,f1))),h2=f2*max(1.f,roundf(hz(j)/max(1.f,f2)));
        float dist=h1-h2;
        add(dist);add(abs(dist));add((hz(j+r.re)*2-h1-h2)*dist/(sqr(dist)+sqr(8+.012f*hz(j))));
        for(int i:{-2,2,-4,4}){
            int l=idx(j+i,NB);auto& z=y.z[l];add(z.v*sg);add(z.e/(u.e+eps));add(z.i*sg);add(f.z[l].re);
        }
        // Box ratios and confidence at multiple time-frequency scales
        auto append=[&](Box z,bool more){
            add(z.ratio(sg));add(z.purity());add(float(z.e));add(float(u.e/(z.e+1.e-7)));
            if(more){add(v-z.ratio(sg));add(float((z.e+z.u)+2*sg*z.g));add(float((z.e+z.u)-2*sg*z.g));}
        };
        for(int bw:{3,12,NB})append(a.box(t,t,j-bw,j+bw),true);
        for(int tw:{3,10,28})for(int bw:{1,9,NB}){
            auto left=a.box(t-tw,t-1,j-bw,j+bw);
            auto right=a.box(t+1,t+tw,j-bw,j+bw);
            append(left+right,true);
            add(left.ratio(sg));add(right.ratio(sg));
            add((left.e-right.e)/(left.e+right.e+1.e-7));
        }
        for(int bw:{3,22,NB})append(a.box(0,n-1,j-bw,j+bw),true);
        // Time continuity along a reassigned frequency
        float num=0,den=1.e-6f,pur=0,dd=0;
        for(int dt:{-1,1,-2,2,-4,4,-7,7}){
            int t2=idx(t+dt,n); auto& z=a.y[t2];
            float center=j+r.re;
            int l=a.match(t2,j,center);
            auto& b=z.z[l];auto& w=a.f[t2].z[l];
            float e=clp(b.v*sg,-1.2f,1.2f);
            float amp=w.a/r.a;float dev=abs(l+w.re-center);
            float g=min(amp,1.3f)/(1+sqr(dev)+abs(dt)*.15f);
            den+=g;num+=g*e;pur+=g*abs(e);dd+=g*abs(e-v);
            add(e);add(amp);add(dev);add(z.z[j].v*sg);add(conf[t2]*sg);
            if(abs(dt)<=2){add(z.z[j].i*sg);add(z.z[j].e/(u.e+eps));add(w.tr);}
        }
        add(num);add(num/den);add(pur/den);add(dd/den);add(den);add(num/den-v);
        count=g.size();assert(count==277);
    }
    return count;
}
