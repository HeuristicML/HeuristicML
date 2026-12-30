constexpr int NK=5,NS=1+NK*(NK+1)/2;
constexpr int PSIZE=144;
struct JointCand{
    float f,q,s,t, mean,maxq,balance;
    float stat[8];
};
struct JointFrame{
    JointCand cand[NK+1];
    int ranks[NK];
    void set(int t,int n,const float*p,const float*y){
        pair<float,int> vals[NPC];
        for(int j=0;j<NPC;j++)vals[j]={-y[t*NPC+j],j};
        sort(vals,vals+NPC);
        for(int l=0;l<NK;l++){
            JointCand& a=cand[l];ranks[l]=vals[l].second;
            const float* u=p+4*(t*NPC+ranks[l]);
            a.f=u[0];a.q=-vals[l].first;a.s=u[1];a.t=u[2];
            float left=0,right=0,mean=0,maxq=0;int j=0;
            for(int off:{-6,-4,-2,-1,1,2,4,6}){
                int v=idx(t+off,n);
                float b=0;
                for(int m=0;m<NPC;m++){
                    float d=pitchdist(a.f,p[4*(v*NPC+m)]);
                    float w=gauss(d/(.022f+.015f*abs(off)));
                    b=max(b,w*y[v*NPC+m]);
                }
                if(off<0)left+=b;else right+=b;
                mean+=b;maxq=max(maxq,b);a.stat[j++]=b;
            }
            a.mean=mean*.125f;a.maxq=maxq;a.balance=min(left,right);
        }
    }
};
struct StateIndex{
    int a[NS],b[NS];
    StateIndex(){
        int p=0;
        for(int i=0;i<NK;i++) for(int j=i+1;j<=NK;j++,p++) a[p]=i,b[p]=j;
        a[p]=b[p]=NK;
    }
};
extern "C" int states(int n,const cx*x,const float*p,const float*q,float*fstate,float*feat){
    int count=0;StateIndex st;
    for(int t=0;t<n;t++){
        JointFrame u={};u.set(t,n,p,q);
        float y[NB];float total=1.e-8f;
        for(int j=0;j<NB;j++){y[j]=abs(x[t*NB+j]);total+=sqr(y[j]);}
        float mx=*max_element(y,y+NB)+1.e-7f;
        int np=0;float tw=1.e-6f,ee=1.e-6f;
        struct Qpeak{float f,w,e,z[NK+1];}pk[NB/2+1];
        for(int j=3;j<NB-1;j++)if(y[j]>=y[j-1] && y[j]>y[j+1] && y[j]>.003f*mx){
            auto& h=pk[np++];float a=lf(y[j-1]),b=lf(y[j]),c=lf(y[j+1]);
            h.f=hz(j+.5f*(c-a)/max(1.e-5f,2*b-c-a));h.w=powf(y[j]/mx,.62f);h.e=sqr(y[j]/mx);tw+=h.w;ee+=h.e;
            for(int k=0;k<NK;k++){
                float f=u.cand[k].f;
                float d=h.f-f*max(1,int(h.f/f+.5f));
                h.z[k]=gauss(d/(6+.011f*h.f));
            }
            h.z[NK]=0;
        }
        for(int k=0;k<NS;k++){
            int i=st.a[k],j=st.b[k];auto& h=u.cand[i];auto& z=u.cand[j];
            float *dst=fstate+8*(t*NS+k);
            dst[0]=h.f;dst[1]=h.q;dst[2]=h.s;dst[3]=h.t;
            dst[4]=z.f;dst[5]=z.q;dst[6]=z.s;dst[7]=z.t;
            Builder r(feat+PSIZE*(t*NS+k));auto add=[&](float v){r.add(v);};
            add(np);add(tw);add(ee);add(mx);add(total);add(i);add(j);
            for(int l:{i,j}){
                auto a=u.cand[l];add(a.f);add(a.q);add(a.s);add(a.t);add(a.mean);add(a.maxq);add(a.balance);
                for(float v:a.stat)add(v);
                add(a.q*a.mean);add(a.q+a.mean);add(a.s-a.t);
            }
            add(h.q+z.q);add(h.q*z.q);add(h.mean+z.mean);add(h.mean*z.mean);
            add(abs(h.f-z.f));add(min(abs(h.f*2-z.f),abs(h.f-z.f*2)));add(h.f/max(1.f,z.f));
            add(i==NK?0:pitchdist(h.f,z.f));
            float mq=0,mt=0,ms=0,mqs=0,mf=0,sq=0;
            for(int v=0;v<NK;v++) if(v!=i && v!=j){
                auto a=u.cand[v];
                if(a.q>mq)mq=a.q,mf=a.f;
                mt=max(mt,a.mean);ms=max(ms,a.s);mqs=max(mqs,a.mean*a.q);sq+=a.q;
            }
            add(mq);add(mt);add(ms);add(mqs);add(mf);add(sq);
            add(h.q-mq);add(z.q-mq);add(h.mean-mt);add(z.mean-mt);add(h.q+z.q-mq-mt);add(h.q+z.q-sq);
            add(z.q/(sq+.01f));add(z.mean/(mt+.01f));add(z.s-ms);add(h.s-ms);
            float em=0,am=0,eb=0,ab=0,sm=0,cm=0,maxmiss=0;
            float ex[2]={},ax[2]={},odd[2]={},cnt[2]={},strong[2]={},low[2]={};
            for(int a=0;a<np;a++){
                auto& v=pk[a]; float h0=v.z[i],h1=v.z[j];
                float m=(1-h0)*(1-h1),c=h0*h1;
                em+=v.e*m;am+=v.w*m;cm+=m;eb+=v.e*c;ab+=v.w*c;sm+=min(h0,h1);
                maxmiss=max(maxmiss,v.e*m);
                for(int b=0;b<2;b++){
                    float p=b?h1*(1-h0):h0*(1-h1);
                    ex[b]+=p*v.e;ax[b]+=p*v.w;cnt[b]+=p;strong[b]=max(strong[b],p*v.e);
                    if(v.f<900)low[b]+=p*v.w;
                    int k=max(1,int(v.f/max(1.f,b?z.f:h.f)+.5f));if(k%2)odd[b]+=p*v.w;
                }
            }
            add(em);add(am);add(eb);add(ab);add(sm);add(cm);add(maxmiss);add(em/ee);add(am/tw);add(eb/ee);add(ab/tw);
            add((em+.04f)/(.05f+eb));add((am+.1f)/(.1f+ab));
            for(int l=0;l<2;l++){
                add(ex[l]);add(ax[l]);add(cnt[l]);add(odd[l]);add(strong[l]);add(low[l]);add(ex[l]/ee);add(ax[l]/tw);
                add(ex[l]/(ex[l]+em+.01f));add(ax[l]/(ax[l]+am+.01f));add(odd[l]/(ax[l]+.01f));add(cnt[l]/(cnt[l]+cm+.02f));
            }
            add(min(ex[0],ex[1])/ee);add(min(ax[0],ax[1])/tw);add((ex[0]+ex[1])/ee);add((ax[0]+ax[1])/tw);
            count=r.size();assert(count<=PSIZE);
        }
    }
    return count;
}
extern "C" void decode(int n,const float*par,const float*state,const float*prob,float*pit){
    StateIndex st;float dp[NS]={},next[NS];vector<int> back(n*NS);
    for(int t=0;t<n;t++){
        auto y=prob+t*NS;
        for(int i=0;i<NS;i++){
            const float *h=state+8*(t*NS+i);
            float e=logf(y[i]+par[0]);
            if(h[0]==0)e+=par[1];
            if(h[4]!=0)e+=par[2];
            auto cost=[&](float a,float b){
                if(min(a,b)==0)return (a+b)>0?par[3]:0;
                return min(par[4],pitchdist(a,b)*par[5]);
            };
            float best=-1.e30f;int bi=0;
            if(!t)best=0;
            else for(int j=0;j<NS;j++){
                const float *g=state+8*((t-1)*NS+j);
                float v=dp[j]-min(cost(h[0],g[0])+cost(h[4],g[4]),cost(h[0],g[4])+cost(h[4],g[0]));
                if(v>best)best=v,bi=j;
            }
            next[i]=best+e;back[t*NS+i]=bi;
        }
        for(int i=0;i<NS;i++)dp[i]=next[i];
    }
    int k=max_element(dp,dp+NS)-dp;
    for(int t=n-1;t>=0;t--){
        float *out=pit+8*t;
        for(int j=0;j<8;j++)out[j]=state[8*(NS*t+k)+j];
        for(int i=0;i<2;i++)if(out[i*4]){
            int v=i?st.b[k]:st.a[k];
            float prob1=0;
            for(int j=0;j<NS;j++) if(st.a[j]==v||st.b[j]==v)prob1+=prob[NS*t+j];
            out[i*4+1]=.35f*out[i*4+1]+.65f*prob1;
        }
        k=back[t*NS+k];
    }
}
