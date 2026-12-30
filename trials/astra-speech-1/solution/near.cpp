// Local evidence including phase evolution of partials and pitch interpolation
struct Partial{
    float f,a,m;cx phase;
};
constexpr int NT=10;
struct NearFrame{
    int np; Partial pk[NB/2+2];
    float f[2],weight[2];cx z[2][NT],bis[2][NT-1];
    void set(const cx*x,const float*m,const float*p,const cx*rot){
        float lev=1.e-7f,mag[NB];
        for(int j=0;j<NB;j++){mag[j]=abs(x[j]);lev+=norm(x[j]);}
        lev=sqrtf(lev);np=0;
        auto interpol=[&](float u){
            int i=idx(int(u),NB-1);float d=clip(u-i);
            return x[i]*rot[i]*(1-d)+x[i+1]*rot[i+1]*d;
        };
        for(int j=3;j<NB-1;j++)if(mag[j]>mag[j+1] && mag[j]>=mag[j-1] && mag[j]>.005f*lev){
            auto& a=pk[np++];
            float l=lf(mag[j-1]),r=lf(mag[j+1]);
            float u=j+.5f*(r-l)/max(2*lf(mag[j])-r-l,1.e-6f);
            a.f=hz(u);a.a=mag[j];a.phase=interpol(u);a.phase/=abs(a.phase)+1.e-8f;
            a.m=(m[j]+.33f*(m[j-1]+m[j+1]))*.6f;
        }
        for(int s=0;s<2;s++){
            f[s]=p[4*s];weight[s]=p[4*s+1];
            for(int k=0;k<NT;k++){
                float h=(k+1)*f[s]/df;
                float mask=clip(.5f+(s==0?.67f:-.67f)*m[idx(int(h+.5f),NB)]);
                cx a=h>=1?interpol(h)*mask:cx(0);
                z[s][k]=a/sqrtf(norm(a)+.00055f*lev*lev);
                if(k)bis[s][k-1]=z[s][k]*conj(z[s][k-1])*conj(z[s][0]);
            }
        }
    }
};
struct Chrono{float phase,first,second,third,bisp,bisp1,diff,mean,coh,interp,linear;};
constexpr int NMAX=144;
extern "C" int near_feats(int n,const cx*x,const float*mask,const float*pitch,int nr,const int*ix,const int*iy,float*out){
    vector<NearFrame> y(n);
    cx r[NB];for(int i=0;i<NB;i++)r[i]=polar1(i*160.f/512);
    for(int t=0;t<n;t++)y[t].set(x+t*NB,mask+t*NB,pitch+8*t,r);
    int count=0;
    for(int i=0;i<nr;i++){
        Builder g(out+i*NMAX);int t=ix[i],u=iy[i],dt=t-u;
        auto& a=y[t];auto& b=y[u];
        Chrono c[4];
        for(int j=0;j<4;j++){
            auto& h=c[j];int s=j/2,v=j%2;
            float f1=a.f[s],f2=b.f[v];
            float w=0,z=0,su=0,bc=0;cx r=polar1(-dt*.005f*(f1+f2)),rot=r;
            for(int k=0;k<NT;k++){
                cx m=a.z[s][k]*conj(b.z[v][k])*rot;
                float q=real(m),e=abs(m);
                if(k==0)h.first=q;
                if(k==1)h.second=q;
                if(k==2)h.third=q;
                z+=q;w+=e;
                su+=norm(a.z[s][k]-b.z[v][k]*conj(rot));
                if(k){float p=dot(a.bis[s][k-1],b.bis[v][k-1]);bc+=p;if(k==1)h.bisp1=p;}
                rot*=r;
            }
            h.bisp=bc; h.phase=z/(w+.9f);h.diff=su;h.mean=z;h.coh=w;
            h.interp=0;h.linear=0;
            if(min(f1,f2)>0 && dt){
                float phi=pitchdist(f1,f2);
                float q=0,r=0;
                for(int k=1;k<dt;k++){
                    float f=f2+(f1-f2)*k/dt;
                    float d=min(pitchdist(f,y[u+k].f[0]),pitchdist(f,y[u+k].f[1]));
                    q+=min(.2f,d);
                    r+=gauss(d/.023f);
                }
                h.interp=gauss((phi+q)/(dt*.034f));
                h.linear=r;
            }
        }
        auto mat=[&](float Chrono::*f){g.matrix(c[0].*f,c[1].*f,c[2].*f,c[3].*f);};
        mat(&Chrono::phase);mat(&Chrono::first);mat(&Chrono::second);mat(&Chrono::third);mat(&Chrono::bisp);mat(&Chrono::bisp1);
        mat(&Chrono::mean);mat(&Chrono::diff);mat(&Chrono::coh);mat(&Chrono::interp);mat(&Chrono::linear);
        // overlap of spectral peaks (with and without phase test)
        float sum=0,den=eps,sq=0,z=0,pco=0,ang=0,alp=0;
        float match[4]={};
        int bi=0;
        for(int k=0;k<a.np;k++){
            const auto& pa=a.pk[k];
            float sigma=7+.0075f*pa.f*min(4,dt);
            while(bi<b.np && b.pk[bi].f<pa.f-2.5f*sigma)bi++;
            for(int h=bi;h<b.np && b.pk[h].f<pa.f+2.5f*sigma;h++){
                auto& pb=b.pk[h];
                float v=gauss((pa.f-pb.f)/sigma);
                float w=v*pa.a*pb.a;
                cx r=pa.phase*conj(pb.phase)*polar1(-dt*.005f*(pa.f+pb.f));
                float a=pa.m*pb.m;
                sum+=w*a;den+=w;sq+=w*abs(a);z+=w*real(r)*a;pco+=w*real(r);ang+=w*(.5f+.5f*real(r))*abs(a);
                alp+=w*min(pa.a,pb.a)/max(pa.a,pb.a);
                int j=2*(pa.m<0)+(pb.m<0);match[j]+=w*abs(a)*clip(.55f+.6f*real(r));
            }
        }
        g.add(sum);g.add(den);g.add(sq);g.add(z);g.add(pco);g.add(pco/den);g.add(ang);g.add(alp/den);
        g.add(sum/den);g.add(z/den);g.add(sum/(sq+eps));g.add((sum+z)/den);g.add((sum+z)/(ang+eps));
        g.matrix(match[0],match[1],match[2],match[3]);
        count=g.size();assert(count<=NMAX);
    }
    return count;
}
// Compare linearly transformed chunks of spectral attributes in pairs
extern "C" void kernels(int d,const float*x,int ng,const int*width,int nr,const int*i,const int*j,int stride,float*out){
    for(int m=0;m<nr;m++){
        const float* u=x+i[m]*d,*v=x+j[m]*d;float* dst=out+m*stride;
        for(int k=0;k<ng;k++){
            float p=0,q=0,r=0;
            for(int a=0;a<width[k];a++){
                p+=u[a]*u[a];q+=v[a]*v[a];r+=u[a]*v[a];
            }
            u+=width[k];v+=width[k];
            *dst++=r;*dst++=r/sqrtf((p+.005f)*(q+.005f));*dst++=r/(p+q+.01f);
            *dst++=min(p,q);*dst++=max(p,q);*dst++=p+q-2*r;*dst++=p+q+2*r;
        }
    }
}
