// Post-grouping tracking: evaluate pitch candidates on the partially
// separated spectrum using spectral and voice evidence.
constexpr int NC2=5, DIM2=156;
struct PostCand{
    float f;int idx;float s;
    bool operator<(const PostCand& b)const{return s>b.s;}
};
struct Sound{
    static const int L=8;
    cx bi[L-1];float amp[L];
    void set(const cx*x,const cx*rot,float f){
        cx u[L];float e=0;
        for(int k=0;k<L;k++){
            float m=(k+1)*f/df;
            int j=idx(int(m),NB-1);float r=clip(m-j);
            u[k]=x[j]*rot[j]*(1-r)+x[j+1]*rot[j+1]*r;
            e+=norm(u[k]);
        }
        for(int k=0;k<L;k++){
            amp[k]=logf(.001f+norm(u[k])/(e+1.e-8f));
            u[k]/=sqrtf(norm(u[k])+.002f*e+1.e-10f);
            if(k)bi[k-1]=u[0]*u[k-1]*conj(u[k]);
        }
    }
    void append(const Sound& o,float w){
        for(int k=0;k<L-1;k++)bi[k]+=o.bi[k]*w;
        for(int k=0;k<L;k++)amp[k]+=o.amp[k]*w;
    }
    void scale(float w){
        for(auto& v:bi)v*=w;
        for(float& a:amp)a*=w;
    }
    float cmp(const Sound& o)const{
        float s=0,k=1e-6f,m=1e-6f;
        for(int j=0;j<L-1;j++){s+=dot(bi[j],o.bi[j]);k+=norm(bi[j]);m+=norm(o.bi[j]);}
        return s/sqrtf(k*m);
    }
    float dist(const Sound& o)const{
        float s=0;for(int j=0;j<L;j++)s+=sqr(amp[j]-o.amp[j]);return s;
    }
};
struct PostFrame{
    PitchFrame p;
    float f,hq,energy,pow,conf;
    PostCand can[NC2];
};
extern "C" int postfeat(int n,const cx*x,const cx*diff,const float*pit,const float*conf,float*f0s,float*out){
    vector<PostFrame> h(2*n);
    cx rot[NB];for(int j=0;j<NB;j++)rot[j]=polar1(j*240.f/512);
    Sound mean[2]={};float freq[2][NF]={},sum[2]={},uf[2]={},uf2[2]={};
    for(int t=0;t<n;t++)for(int s=0;s<2;s++){
        auto& z=h[t*2+s];
        int ix=t*8+4*((conf[t]<0)^s);
        z.f=pit[ix];z.hq=pit[ix+1];z.conf=abs(conf[t]);
        float a[NB];cx y[NB];float en=0,pw=0;
        for(int j=0;j<NB;j++){
            y[j]=(x[NB*t+j]+diff[NB*t+j]*(s?-1.f:1.f))*.5f;
            a[j]=abs(y[j]);pw+=sqr(a[j]);en+=norm(x[NB*t+j]);
        }
        z.p.analyze(a);z.energy=en;z.pow=pw;
        if(z.f){
            float w=z.conf*z.hq*clip(pw*2);
            Sound snd;snd.set(y,rot,z.f);mean[s].append(snd,w);
            sum[s]+=w; uf[s]+=z.f*w;uf2[s]+=z.f*z.f*w;
            for(int j=0;j<NF;j++)freq[s][j]+=w*gauss(pitchdist(z.f,f0(j))/.055f);
        }
    }
    for(int s=0;s<2;s++){
        mean[s].scale(1/(sum[s]+.01f));
        uf[s]/=sum[s]+.01f;uf2[s]=sqrtf(max(0.f,uf2[s]/(sum[s]+.01f)-uf[s]*uf[s]));
        for(float& v:freq[s])v/=(sum[s]+.1f);
    }
    int count=0;
    for(int t=0;t<n;t++)for(int s=0;s<2;s++){
        const int id=t*2+s;
        auto& z=h[id];auto& g=h[t*2+1-s];auto& a=z.p;
        PostCand best[NF];int l=0;
        for(int j=1;j<NF-1;j++){
            auto v=a.score[j];if(v.s<a.score[j-1].s||v.s<a.score[j+1].s)continue;
            best[l++]={f0(j),j,v.s+.092f*v.e+.22f*freq[s][j]};
        }
        sort(best,best+l);int m=0;
        if(z.f>0)z.can[m++]={z.f,idx(int(log2f(z.f/56.25f)*64+.5f),NF),z.hq};
        for(int j=0;j<l && m<NC2;j++){
            bool add=true;
            for(int k=0;k<m;k++)if(abs(best[j].idx-z.can[k].idx)<4)add=false;
            if(add)z.can[m++]=best[j];
        }
        while(m<NC2){z.can[m]={f0(40+14*m),40+14*m,.0f};m++;}
        cx y[NB];for(int j=0;j<NB;j++)y[j]=(x[t*NB+j]+diff[t*NB+j]*(s?-1.f:1.f))*.5f;
        for(int u=0;u<NC2;u++){
            auto b=z.can[u];float f=b.f;int k=b.idx;
            f0s[id*NC2+u]=f;
            Builder r(out+(id*NC2+u)*DIM2);auto add=[&](float x){r.add(x);};
            auto v=a.score[k];auto o=g.p.score[k];
            add(f);add(u);add(z.f);add(g.f);add(z.hq);add(g.hq);add(z.conf);add(b.s);add(f==z.f);add(abs(f-z.f));add(abs(f-g.f));
            add(z.pow);add(z.energy);add(g.pow);add(z.pow/(z.energy+eps));add(g.pow/(z.energy+eps));
            add(a.mx);add(a.E);add(a.U);add(a.W);add(a.np);
            add(v.s);add(v.e);add(v.odd);add(v.w);add(v.r);add(v.odd/(v.w+.01f));
            add(o.s);add(o.e);add(o.w);add(o.odd);add(v.s-o.s);add(v.e-o.e);add(v.w-o.w);add(v.odd-o.odd);
            add(v.s-a.score[a.high].s);add(g.p.score[g.p.high].s);add(a.score[a.high].s);
            add(freq[s][k]);add(freq[1-s][k]);add(freq[s][k]-freq[1-s][k]);add((freq[s][k]+.02f)/(freq[1-s][k]+.02f));
            add(uf[s]);add(uf[1-s]);add(abs(f-uf[s]));add(abs(f-uf[1-s]));add(uf2[s]);add(uf2[1-s]);
            // temporal support in the partially separated signal
            float sup=0,vs=0,other=0;
            for(int dt:{-7,-3,-1,1,3,7}){
                int j=idx(t+dt,n);
                auto& y=h[2*j+s];auto& r=h[2*j+1-s];
                float d=pitchdist(y.f,f),d2=pitchdist(r.f,f);
                int w=2+abs(dt);float mx=-1;
                for(int i=max(0,k-w);i<=min(NF-1,k+w);i++)mx=max(mx,y.p.score[i].s);
                add(mx);add(y.p.score[k].s);add(mx-y.p.score[y.p.high].s);add(d);add(d2);add(y.pow);add(y.hq);
                sup+=y.hq*gauss(d/(.035f+.013f*abs(dt)));vs+=mx;
                other+=r.hq*gauss(d2/(.035f+.013f*abs(dt)));
            }
            add(vs);add(sup);add(other);add(sup-other);
            Sound t1,t2;t1.set(y,rot,f);t2.set(x+t*NB,rot,f);
            for(const Sound& q:{t1,t2}){
                add(q.cmp(mean[s]));add(q.cmp(mean[1-s]));add(q.cmp(mean[s])-q.cmp(mean[1-s]));
                add(q.dist(mean[s]));add(q.dist(mean[1-s]));add(q.dist(mean[s])-q.dist(mean[1-s]));
                add(dot(q.bi[0],mean[s].bi[0]));add(dot(q.bi[0],mean[1-s].bi[0]));
            }
            for(float val:t1.amp)add(val);
            float exc=0,amp=0,miss=0,ew=0;
            for(int j=0;j<a.np;j++){
                auto p=a.peaks[j];
                float dev=abs(p.f-f*max(1,int(p.f/f+.5f)));
                float dev2=abs(p.f-g.f*max(1,int(p.f/max(1.f,g.f)+.5f)));
                float r=gauss(dev/(5+.011f*p.f)),b=gauss(dev2/(8+.012f*p.f));
                float h=r*(1-b);
                exc+=p.e*h;amp+=p.w*h;ew+=p.e*(1-b);miss+=p.w*(1-b);
            }
            add(exc);add(amp);add(exc/a.E);add(amp/a.W);add(exc/(ew+.01f));add(amp/(miss+.01f));add(ew);add(miss);
            count=r.size();assert(count<=DIM2);
        }
    }
    return count;
}
// single-source pitch track decoding
extern "C" void postdecode(int n,const float*f,const float*y,float*out){
    constexpr int K=NC2;
    for(int s=0;s<2;s++){
        vector<int>back(n*K);
        float dp[K]={},tmp[K];
        for(int t=0;t<n;t++){
            const float* q=y+(2*t+s)*K;const float* h=f+(2*t+s)*K;
            for(int j=0;j<K;j++){
                float v=-1.e30f;int k=0;
                if(t)for(int b=0;b<K;b++){
                    float d=pitchdist(h[j],h[b-2*K]);
                    float r=dp[b]-min(.52f,4*d);if(r>v)v=r,k=b;
                } else v=0;
                tmp[j]=v+logf(q[j]+.1f);back[t*K+j]=k;
            }
            for(int i=0;i<K;i++)dp[i]=tmp[i];
        }
        int v=max_element(dp,dp+K)-dp;
        for(int t=n-1;t>=0;t--){
            int id=2*t+s;
            out[id*2]=f[id*K+v];out[id*2+1]=y[id*K+v];v=back[t*K+v];
        }
    }
}
