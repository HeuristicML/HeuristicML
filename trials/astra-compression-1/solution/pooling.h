#pragma once
#include "common.h"
#include "parallel.h"

// A flat statistical logarithmic opinion pool (Bernoulli logistic regression).
// Fitted by block EM with Polya-Gamma augmentation.  A block contributes
// additive expected sufficient statistics: X' E[omega] X, X' (y-1/2).
// The M step is a fresh direct Cholesky solve with a normal prior.
// Log probabilities from elementary models form the covariates X.
// With known sampling offset -b and weights h, let u=X*beta-b.
// The augmented log likelihood per datum, up to constants, is
//   h [(y-1/2)*u - omega*u*u/2] + log density of latent terms.
// Omega's conditional mean is tanh(u/2)/(2*u). Use that moment to
// tabulate complete-data cross products (and no derivatives).
template<int N> struct Pool {
    static constexpr int BLOCK=128;
    static constexpr float FORGET=36000.f, RIDGE=75.f;
    static constexpr float PARENT=20000.f, SHARE=750.f;
    static constexpr float PL=.45f, CTRL=.85f;
    static constexpr int D=(N+15)/16*16;
    struct Parent {
        alignas(64) float B[D]{},A[N][D]{};
        float size=0;
    };
    alignas(64) float beta[D]{},mu[D]{};
    void init(int g){
        int order[]={1,3,5,6,8,9};
        int k=min(order[g],Text::O-1);
        for(int i=0;i<=k;i++)beta[i]=mu[i]=(1.f-PL)/(k+1);
        beta[N-5]=mu[N-5]=PL;
    }
    struct Batch {
        alignas(64) float X[BLOCK][D]{};
        float t[BLOCK], omega[BLOCK];
        int n;
    } batch[2];
    int cur=0, n=0, next=8, install=0;
    alignas(64) std::atomic<bool> busy{false};
    Parent* parent=nullptr;
    Batch* task=nullptr;
    alignas(64) float result[D]{};
    alignas(64) float B[D]{};
    alignas(64) float A[N][D]{};

    inline float score(const float *x) const {
        float z=0;
        #pragma omp simd reduction(+:z)
        for(int i=0;i<D;i++)z+=beta[i]*x[i];
        return z;
    }
    static inline float PG(float z){
        // E PG(1,z) = tanh(z/2)/(2z)
        if(fabsf(z)<0.5f) return 0.25f-z*z*(1.f/48-z*z*(1.f/480));
        return (tbl.prob(z)-0.5f)/z;
    }
    void observe(const float*x,int bit,float z,Parent&p,Queue&queue){
        Batch &data=batch[cur];
        auto &X=data.X;auto&t=data.t;auto&omega=data.omega;
        memcpy(X[n],x,N*sizeof(float));
        {
            // Case-control sampling modeled with fractional counts.
            // The reference for the sampling odds is an a priori blend
            // of suffix predictors and PPM, NOT the fitted regression.
            // The log odds in the selected population shift by -base.
            float base=0;
            for(int k=0;k<Text::O;k++)base+=mu[k]*x[k];
            base+=PL*x[N-5];
            base=clamp(base*CTRL,-8.f,8.f);
            float rate=2*tbl.prob(bit?-base:base);
            omega[n]=rate*PG(z-base);
            t[n]=rate*(bit-.5f)+omega[n]*base;
        }
        // Fixed number of observations until the next coefficients take
        // effect. In the meantime another batch can start accumulating.
        if(++n==install){
            while(busy.load(std::memory_order_acquire))std::this_thread::yield();
            memcpy(beta,result,sizeof(beta));
        }
        if(n==next){
            data.n=n;
            task=&data;
            parent=&p;
            busy.store(true,std::memory_order_relaxed);
            queue.submit({[](void*r){
                auto&s=*static_cast<Pool*>(r);
                s.em(*s.parent,*s.task);
                s.busy.store(false,std::memory_order_release);
            },this});
            cur^=1;next=min(BLOCK,next+16);
            install=min(next,48);
            n=0;
        }
    }
    void solve(const float a[][D],const float *b,float *w){
        // in-place Cholesky on a work copy of the normal equations
        alignas(64) float c[N][D];
        for(int i=0;i<N;i++){
            memcpy(c[i],a[i],D*sizeof(float));
            c[i][i]+=RIDGE;
            w[i]=b[i]+RIDGE*mu[i];
        }
        for(int i=0;i<N;i++){
            const float d=1.f/sqrtf(max(1.f,c[i][i]));
            for(int k=i;k<N;k++) c[i][k]*=d;
            w[i]*=d;
            for(int j=i+1;j<N;j++){
                float u=c[i][j];
                w[j]-=w[i]*u;
                #pragma omp simd
                for(int k=j&~15;k<D;k++) c[j][k]-=c[i][k]*u;
            }
        }
        for(int i=N-1;i>=0;i--){
            float u=w[i];
            for(int j=i+1;j<N;j++) u-=w[j]*c[i][j];
            w[i]=u/c[i][i];
        }
    }
    __attribute__((noinline)) void em(Parent&p,const Batch&data){
        int n=data.n;
        auto &X=data.X;auto&t=data.t;auto&omega=data.omega;
        float keep=1-float(n)/FORGET;
        alignas(64) float b[D]{},a[N][D]{};
        static_assert(BLOCK%4==0);
        for(int i=0;i<n;i+=4){
            const auto *r=X+i;
            for(int j=0;j<N;j++){
                float u=r[0][j]*omega[i],v=r[1][j]*omega[i+1],s=r[2][j]*omega[i+2],h=r[3][j]*omega[i+3];
                b[j]+=t[i]*r[0][j]+t[i+1]*r[1][j]+t[i+2]*r[2][j]+t[i+3]*r[3][j];
                #pragma omp simd
                for(int k=j&~15;k<D;k++) a[j][k]+=r[0][k]*u+r[1][k]*v+r[2][k]*s+r[3][k]*h;
            }
        }

        for(int j=0;j<N;j++){
            B[j]=B[j]*keep+b[j];
            for(int k=0;k<D;k++)A[j][k]=A[j][k]*keep+a[j][k];
        }
        {
            // Partial pooling. Borrow up to SHARE effective observations
            // from the broader stratum. Both sets of sufficient statistics
            // age via uniform exponential discount (including both classes).
            float rem=1-float(n)/PARENT;
            p.size=p.size*rem+n;
            float w=min(1.f,SHARE/p.size);
            for(int j=0;j<N;j++){
                p.B[j]=p.B[j]*rem+b[j];b[j]=B[j]+p.B[j]*w;
                for(int k=0;k<D;k++){
                    p.A[j][k]=p.A[j][k]*rem+a[j][k];
                    a[j][k]=A[j][k]+p.A[j][k]*w;
                }
            }
            solve(a,b,result);
        }
        for(int j=0;j<N;j++)if(!(fabsf(result[j])<100)){
            memset(result,0,sizeof(result));memset(A,0,sizeof(A));memset(B,0,sizeof(B));break;
        }

    }
};

// Calibration by the ratios of observed to expected counts in
// each histogram bin, with equal pseudocounts in both.
struct Hist {
    float h=0,f=0,p=0,q=0;
    inline float estimate(float prob, float prior)const{
        float a=prob*(h+prior)*(q+prior), b=(1-prob)*(f+prior)*(p+prior);
        return a/(a+b);
    }
    inline void see(float prob, int y){
        h+=y;f+=1-y;p+=prob;q+=1-prob;
        if(p+q>200000){h*=.5f;f*=.5f;p*=.5f;q*=.5f;}
    }
};
