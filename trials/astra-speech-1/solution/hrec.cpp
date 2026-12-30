// Descriptors of a harmonic relative to other harmonics in the recording.
// All profiles are per recording, based on the provisional assignment.
constexpr int KH=14,PHM=425;
struct Tone{
    cx y,x,v;float mag,partial,share,gap,w;
    float local,global;
    cx pm,tr,c1,c2,c3; // harmonic phase prior and trajectory estimate
    float pre,avg,coh,agreement,near,late;
};
struct HProfile{
    float f,q,e,gl,qual;Tone y[KH+1];
    void set(int t,int s,const cx* x,const cx*d,const cx*r,const float* fp){
        f=fp[0]; q=fp[1];float f2=fp[s?-2:2],q2=fp[s?-1:3];
        float sg=s?-1:1;e=1.e-8f;
        for(int j=4;j<NB;j++)e+=norm(x[j]+sg*d[j])*.25f;
        qual=q*clip(e*2.5f);
        for(int h=1;h<=KH && h*f<3980 && f>0;h++){
            Tone& z=y[h];float g=h*f/df; int j=idx(int(g),NB-1);float a=clip(g-j);
            z.x=x[j]*r[j]*(1-a)+x[j+1]*r[j+1]*a;
            z.y=(z.x+sg*(d[j]*r[j]*(1-a)+d[j+1]*r[j+1]*a))*.5f;
            z.v=z.y/sqrtf(norm(z.y)+.001f*e+eps);
            z.mag=abs(z.y);z.partial=z.mag/sqrtf(e);z.share=dot(z.y,z.x)/(norm(z.x)+eps);
            z.gap=abs(h*f-f2*max(1.f,roundf(h*f/max(1.f,f2))));
            z.w=1-clip(q2*1.6f)*gauss(z.gap/(27+.008f*f*h));
        }
    }
};
struct VoiceSummary{
    cx phi[4][KH+1];float level[KH+1],mass;
    void add(const HProfile& h,float wt=1){
        float w=h.qual*wt;mass+=w;
        for(int i=1;i<=KH;i++){
            level[i]+=h.y[i].partial*w;
            for(int j=1;j<=min(i,3) && i+j<=KH;j++)
                phi[j][i+j]+=h.y[j].v*h.y[i].v*conj(h.y[i+j].v)*w;
        }
    }
    cx other(const HProfile& v,int k)const{
        cx val=0;
        for(int i=1;i<=min(k-1,KH-k);i++)val+=v.y[k+i].v*v.y[k-i].v;
        return val;
    }
    void extra(HProfile &v,cx Tone::*out){
        auto y=v.y;
        for(int i=1;i<=KH;i++) for(int j=1;j<=min(3,i) && i+j<=KH;j++){
            cx u=phi[j][i+j];
            y[i+j].*out+=conj(u)*y[i].v*y[j].v;
            if(i!=j){
                y[j].*out+=u*y[i+j].v*conj(y[i].v);
                y[i].*out+=u*y[i+j].v*conj(y[j].v);
            }
        }
    }
    void finish(){
        for(int i=1;i<=KH;i++){
            level[i]/=(mass+.01f);
            for(int j=1;j<=3;j++)phi[j][i]/=(mass+.01f);
        }
    }
    void apply(HProfile& v){
        const auto* y=v.y;
        for(int i=1;i<=KH;i++){
            v.y[i].global=level[i]*sqrtf(v.e);
            for(int j=1;j<=min(i,3) && i+j<=KH;j++){
                cx a=phi[j][i+j];
                v.y[i+j].pm+=conj(a)*y[i].v*y[j].v;
                if(i!=j){
                    v.y[i].pm+=a*conj(y[j].v)*y[i+j].v;
                    v.y[j].pm+=a*conj(y[i].v)*y[i+j].v;
                }
            }
        }
    }
};
extern "C" int hrec(int n,const cx*x,const cx*d,const cx*der,const float*p,const float*conf,int nr,const int*ix,float*out){
    vector<HProfile> h(2*n);VoiceSummary vs[2]={};cx r[NB];
    for(int j=0;j<NB;j++)r[j]=polar1(j*240.f/512);
    for(int t=0;t<n;t++)for(int s=0;s<2;s++){
        auto& z=h[2*t+s];z.set(t,s,x+NB*t,d+NB*t,r,p+4*t+2*s);vs[s].add(z);
    }
    for(auto& v:vs)v.finish();
    for(int t=0;t<n;t++)for(int s=0;s<2;s++){
        auto& z=h[2*t+s];vs[s].apply(z);
        if(z.f<=0)continue;
        struct Pred{
            cx y;float ma,e,sw,r,b,a,w2;
        } u[KH+1]={};
        for(int dt:{-1,1}){
            float f=z.f,rel=1;cx spin=1;
            for(int step=1;step<=7;step++){
                int t1=t+step*dt;if(t1<0 || t1>=n)break;
                auto& b=h[2*t1+s];
                if(!b.f)break;
                float dc=pitchdist(f,b.f);
                rel*=gauss(dc/.075f);
                if(rel<.03f)break;
                spin*=polar1(-.005f*dt*(b.f+f));
                f=b.f;cx w=spin;
                float prob=(b.q+.07f)*rel/(1.f+.065f*sqr(float(step)));
                for(int j=1;j<=KH;j++){
                    auto& m=u[j];auto& a=b.y[j];
                    float pr=prob*(.1f+.9f*a.w);
                    m.r+=pr;m.b+=a.mag*pr;m.e+=norm(a.y)*pr;
                    if(step<=4){
                        m.y+=a.y*w*pr;
                        m.ma+=a.mag*pr;m.sw+=pr;
                    }
                    if(step==2){if(dt<0)z.y[j].near=a.mag;else z.y[j].late=a.mag;}
                    w*=spin;
                }
            }
        }
        cx ph=vs[s].phi[1][2];
        for(int j=1;j<=KH;j++){
            Tone& b=z.y[j];auto& m=u[j];b.local=m.b/(m.r+.02f);
            b.tr=m.y/(m.sw+.02f);b.avg=m.ma/(m.sw+.02f);
            b.coh=abs(m.y)/(m.ma+.0001f);
            b.agreement=dot(m.y,b.x)/(m.ma*abs(b.x)+eps);
            if(j==1)b.pre=dot(sqr(b.x)*conj(z.y[2].v),ph)/(norm(b.x)+eps);
            else if(j==2)b.pre=dot(sqr(z.y[1].v)*conj(b.x),ph)/(abs(b.x)+eps);
        }
    }
    for(int t=0;t<n;t++)for(int s=0;s<2;s++){
        auto& z=h[2*t+s];if(z.q<=.02f)continue;
        VoiceSummary vl={},vf={};
        for(int dt=-10;dt<=10;dt++)if(abs(dt)>1 && t+dt>=0 && t+dt<n){
            auto& b=h[2*(t+dt)+s];
            float w=gauss(pitchdist(z.f,b.f)/.13f)*gauss(dt/5.f);
            vl.add(b,w);
        }
        for(int t1=0;t1<n;t1+=4){
            const auto& b=h[2*t1+s];if(!b.f || abs(t-t1)<=3)continue;
            float w=gauss(pitchdist(z.f,b.f)/.11f); if(w<.025f)continue;
            float e=0;
            for(int i=1;i<=8;i++)e+=sqr(z.y[i].partial-b.y[i].partial);
            vf.add(b,w/(.10f+e));
        }
        vl.finish();vf.finish();vl.extra(z,&Tone::c1);vf.extra(z,&Tone::c2);
        vs[1-s].extra(z,&Tone::c3);
    }
    int count=0;
    for(int i=0;i<nr;i++){
        int id=ix[i],t=id/NB,j=id%NB;int flip=conf[t]<0;
        Builder g(out+i*PHM+277);auto add=[&](float f){g.add(f);};auto put=[&](cx v){add(real(v));add(imag(v));};
        float amp=abs(x[id])+1.e-5f;cx rot=conj(x[id]*r[j])/(amp*amp+eps);
        float inst=hz(j+clp(imag(der[id]*conj(x[id]))/(amp*amp+eps),-2.f,2.f));
        float attr[2][14];cx uh[2][6];
        for(int k=0;k<2;k++){
            int s=flip^k;
            const HProfile& z=h[2*t+s];float f=z.f;
            int b=f<40?0:max(1,int(.5f+inst/f));
            float f0=b*f,dist=f0-inst,gap=f0-hz(j);
            float pr=gauss(dist/(6+.012f*hz(j))),u=gauss(gap/16.f);
            if(b>KH)b=0;
            const auto& a=z.y[b];
            add(f);add(z.q);add(abs(dist));add(abs(gap));add(pr);add(pr*z.q);add(b);
            add(a.mag);add(a.partial);add(a.share);add(a.gap);add(a.w);add(a.global/amp);add(a.local/amp);add(a.mag/amp);
            add(a.global*u/amp);add(a.local*u/amp);add(a.near/amp);add(a.late/amp);add(a.avg/amp);
            add(a.pre);add(a.coh);add(a.agreement);
            cx b1=a.tr*rot,b2=a.pm*rot*amp;
            put(b1);put(b1*u);put(b2);put(b2*u);
            add(abs(a.pm));add(dot(a.pm,a.x)/(abs(a.x)+eps));
            add(abs(1.f-b1*u));add(a.mag/(a.global+.001f));add(a.mag/(a.local+.001f));
            float sum=0;
            for(int off:{-2,-1,1,2}){
                float v=z.y[idx(b+off,KH+1)].mag;
                sum+=v;add(v/amp);
            }
            add(sum/amp);add(a.mag/(sum+.001f));
            add(z.y[1].mag/amp);add(z.y[2].mag/amp);add(z.y[3].mag/amp);
            float r[14]={pr*z.q,pr,pr*(a.local+.001f),u*a.local,u*a.global,u*real(b1),u*real(b2),pr*a.agreement,u*a.avg,z.q,a.local/amp,a.pre,u*sum,dist};
            copy(r,r+14,attr[k]);
            cx *p=uh[k];
            p[0]=b1*u;p[1]=b2*u;p[2]=a.c1*rot*(amp*u);p[3]=a.c2*rot*(amp*u);p[4]=a.c3*rot*(amp*u);
            if(b>0 && 2*b<=KH){
                auto& y=z.y[b*2];auto phi=b<=3?vs[s].phi[b][b*2]:cx(0);
                p[5]=phi*y.v*sqr(rot*amp)*u;
            }else p[5]=0;
            put(p[2]);put(p[3]);put(p[4]);put(p[5]);
            add(dot(a.c1,a.x)/(abs(a.x)+eps));add(dot(a.c2,a.x)/(abs(a.x)+eps));
            add(abs(a.c1));add(abs(a.c2));
        }
        for(int j=0;j<14;j++){
            float u=attr[0][j],v=attr[1][j];add(u-v);
            if(j<5 || j==8 || j==10 || j==12)add((u+.003f)/(v+.003f));
        }
        for(int j=0;j<6;j++)put(uh[0][j]-uh[1][j]);
        count=g.size();assert(count==148);
    }
    return count;
}

// Append selected columns from the harmonic descriptors to the
// features for the imaginary component of the mask.
extern "C" void copycols(int n, const float*source, float*dest){
    for(int i=0;i<n;i++){
        const float* p=source+i*PHM+277;float* q=dest+i*DIMPH+148;
        for(int s:{0,57})for(int j:{1,2,3,5,6,10,11,15,16,21,23,24,25,26,27,28,29,30,31,40,45,46,47,48,51,52,55})*q++=p[s+j];
        for(int j=136;j<148;j++)*q++=p[j];
    }
}
