// Complex source ratio evidence. The demodulated window derivative gives
// a complex frequency. For a pair of tones, this is a weighted sum of
// their frequencies with the complex source ratios as weights.
constexpr int DIMPH=214;
inline cx ratio(cx a,cx b){return a*conj(b)/(norm(b)+1.e-10f);}
inline cx cfreq(cx a,cx b){cx r=ratio(b,a);return cx(imag(r),-real(r));}
inline float wrat(cx x,cx y){return 2*dot(x,y)/(norm(x)+norm(y)+eps);}
struct ComplexSpec{cx x,d,t,a,ad,at;};
extern "C" int phase_feats(int n,const ComplexSpec*b,const ComplexSpec*aux,const float*pit,const float*mask,const float*conf,int nr,const int*ix,float*out){
    cx rot[NB];
    for(int j=0;j<NB;j++)rot[j]=polar1(j*(160.f-240.f)/512);
    int count=0;
    for(int i=0;i<nr;i++){
        int id=ix[i],t=id/NB,j=id%NB;
        Builder h(out+i*DIMPH);
        auto add=[&](float r){h.add(r);};auto put=[&](cx x){h.add(real(x));h.add(imag(x));};
        auto z=b[id];const float *f=pit+t*8;
        float sg=conf[t]<0?-1:1;
        cx x=z.x,y=z.a*sg,r=ratio(y,x),d=cfreq(x,z.d),g=ratio(z.t,x);
        float w=wrat(x,y);
        add(j);add(abs(x));add(abs(y));add(mask[id]);add(abs(conf[t]));
        put(r);add(abs(r));add(w);put(d);put(g);put(cfreq(x,z.ad*sg));put(ratio(z.at*sg,x));
        // Candidate partial positions and complex demodulated slope
        auto tone=[&](float f1,float f2){
            float gap=f1-f2,z=gap/(.42f+gap*gap);
            add(gap);add(abs(gap));add((2*real(d)-f1-f2)*z);add(2*imag(d)*z);add(real(g)*z);
        };
        float h0[2];
        for(int s=0;s<2;s++){
            float v=f[4*s]/df;
            add(v);add(f[4*s+1]);
            h0[s]=v*max(1.f,roundf((j+clp(real(d),-2,2))/max(1.f,v)))-j;
            add(h0[s]);add(abs(h0[s]-real(d)));
        }
        tone(h0[0],h0[1]);
        cx Y[2],D[2],G[2];float mu[2],peak[2];
        for(int s=0;s<2;s++){
            float k=s?-sg:sg;
            Y[s]=x+k*z.a;D[s]=cfreq(Y[s],z.d+k*z.ad);G[s]=ratio(z.t+k*z.at,Y[s]);
            add(abs(Y[s]));put(D[s]);put(G[s]);add(abs(real(D[s])-h0[s]));add(abs(real(D[s])-real(d)));
            float e=1.e-8f,v=0,p=0,ld=0,pow=0;
            for(int l=max(-3,-j);l<=min(3,NB-1-j);l++){
                auto a=b[id+l];cx u=a.x+k*a.a;
                float wt=norm(u)*gauss(.72f*l);
                float delta=clp(real(cfreq(u,a.d+k*a.ad)),-1.3f,1.3f);
                e+=wt;v+=l*wt;p+=(l+delta)*wt;
                if(wt>pow)ld=l+delta,pow=wt;
            }
            mu[s]=p/e;peak[s]=ld;add(mu[s]);add(v/e);add(ld);add(e);add(pow/e);
        }
        tone(real(D[0]),real(D[1]));tone(mu[0],mu[1]);tone(peak[0],peak[1]);
        put(D[0]-D[1]);put(G[0]-G[1]);
        put(ratio(2.f*d-D[0]-D[1],D[0]-D[1]));
        // Changes in apparent speaker balance with time/frequency
        for(int axis=0;axis<2;axis++){
            for(int a=1;a<=2;a++){
                int l=axis?idx(t-a,n)*NB+j:t*NB+idx(j-a,NB);
                int u=axis?idx(t+a,n)*NB+j:t*NB+idx(j+a,NB);
                cx m1=ratio(b[l].a*sg,b[l].x),m2=ratio(b[u].a*sg,b[u].x);
                float w1=wrat(b[l].x,b[l].a*sg),w2=wrat(b[u].x,b[u].a*sg);
                float v=w2-w1;
                put(m1);put(m2);put((m1+m2)*.5f);add(v);add((w2+w1)*.5f);
                add((norm(b[u].x)-norm(b[l].x))/(norm(b[u].x)+norm(b[l].x)+eps));
                add(v*(axis?real(d):imag(d)));add(v*(axis?imag(d):real(d)));add(v*(axis?imag(g):real(g)));
            }
        }
        if(aux){
            auto b=aux[id];cx c=rot[j];
            cx mg=ratio(b.a*sg,b.x);
            put(mg);put(mg-r);put(ratio(b.x*c,x));put(ratio(b.a*c*sg,x));
            auto e=cfreq(b.x,b.d);
            put(e);put(e-d);put(ratio(b.t,b.x));
            float p=real(D[0]-D[1]);
            add(imag(e)*p);add(real(e)*p);
            add(wrat(b.x,b.a*sg));
            for(float k:{sg,-sg}){
                auto u=b.x+k*b.a;
                put(cfreq(u,b.d+k*b.ad));put(ratio(u*c,x));
            }
        }
        count=h.size();assert(count==148);
    }
    return count;
}
