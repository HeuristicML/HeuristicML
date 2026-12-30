#include <bit>
#pragma once
#include "coding.h"

// Ridge regularized log-linear pooling of conditional odds.
// Estimation by streaming Polya-Gamma EM, grouped into batches. No gradients.
// The posterior of the auxiliary variable given log-odds z has mean
// tanh(z/2)/(2*z). Hence the expected complete log likelihood is quadratic,
// with sufficient stats A=sum(E[omega]*x*x'), b=sum((observation-.5)*x).
// The M step solves (A+ridge*I) w = b+ridge*prior by direct decomposition.
inline float pgMean(float z){
    // tanh continued fraction. Work with magnitude clipped for numerical stability.
    float t=min(20.f,fabsf(z));
    if(t>=8.f)return .5f/t;
    float x=t*t*.25f;
    return .25f/(1.f+x/(3.f+x/(5.f+x/(7.f+x/(9.f+x/(11.f+x/13.f))))));
}

template<int N>
struct alignas(64) Vec {
    float v[N];
    float& operator[](int i) {return v[i];}
    inline float dot(const Vec &o) const {
        float s=0;
        for(int i=0;i<N;++i)s+=v[i]*o.v[i];
        return s;
    }
};

template<int N>
struct Equations {
    using V=Vec<N>;
    // upper triangle, including N-N%16 aligned padding on the left
    V a[N];
    V b;
    static_assert(N%16==0);
    // Block update for locality
    __attribute__((noinline)) void include(int rows,const V* X,const float* weight,const float* t,float fade){
        for(int j=0;j<N;++j)b[j]*=fade;
        for(int k=0;k<rows;++k){
            float y=t[k];
            for(int j=0;j<N;++j)b[j]+=y*X[k].v[j];
        }
        constexpr int R=8, C=32;
        for(int i=0;i<N;i+=R){
            alignas(64) float yw[1024][R];
            for(int k=0;k<rows;++k)for(int r=0;r<R;++r)yw[k][r]=X[k].v[i+r]*weight[k];
            int j=(i/16)*16;
            auto panel=[&]<int M>() __attribute__((always_inline)) {
                alignas(64) float s[R][M];
                for(int r=0;r<R;++r)for(int c=0;c<M;++c)s[r][c]=0;
                for(int k=0;k<rows;++k){
                    #pragma GCC unroll 8
                    for(int r=0;r<R;++r){
                        for(int c=0;c<M;++c)s[r][c]+=yw[k][r]*X[k].v[j+c];
                    }
                }
                for(int r=0;r<R;++r)for(int c=0;c<M;++c)a[i+r][j+c]=a[i+r][j+c]*fade+s[r][c];
            };
            for(;j+C<=N;j+=C)panel.template operator()<C>();
            if(j<N)panel.template operator()<16>();
        }
    }
    __attribute__((noinline)) void solve(V& w,const V& prior,float ridge){
        V l[N];
        for(int i=0;i<N;++i){
            w[i]=b[i]+ridge*prior.v[i];
            for(int j=i&-16;j<N;++j)l[i][j]=a[i][j];
            l[i][i]+=ridge;
        }
        // Cholesky
        for(int i=0;i<N;++i){
            int s=i&-16;
            float t=1.f/sqrtf(max(l[i][i],ridge*.01f));
            for(int j=s;j<N;++j)l[i][j]*=t;
            l[i][i]=t;
            w[i]*=t;
            for(int k=i+1;k<N;++k){
                float m=l[i][k];
                w[k]-=m*w[i];
                for(int j=k&-16;j<N;++j)l[k][j]-=l[i][j]*m;
            }
        }
        for(int i=N-1;i>=0;--i){
            float s=0;
            for(int j=i+1;j<N;++j)s+=w[j]*l[i][j];
            w[i]=(w[i]-s)*l[i][i];
        }
    }
};

#include <thread>
#include <semaphore>

// Fixed one-batch publishing delay, so a worker can do the large linear
// algebra while the next bits are coded. No dependence on thread timing.
template<int N,int B>
struct AsyncPool {
    static_assert(B<=1024);
    using V=Vec<N>;
    V w{},solution{},center{};
    Equations<N> stats{};
    struct Batch {V data[B];float t[B];} buffers[2];
    int curr=0,k=0;
    binary_semaphore ready{0},finished{1};
    thread worker;
    bool stop=false;
    float horizon=55000, ridge=100;
    void init(V prior){
        center=solution=w=prior;
        worker=thread([this]{
            for(;;){
                ready.acquire();
                if(stop)break;
                fit(buffers[curr^1]);
                finished.release();
            }
        });
    }
    ~AsyncPool(){
        if(worker.joinable()){
            finished.acquire();stop=true;ready.release();worker.join();
        }
    }
    inline float predict(const V& x){return w.dot(x);}
    inline void add(const V& x,int y){
        Batch& b=buffers[curr];
        b.data[k]=x;b.t[k]=y-.5f;
        if(++k==B){
            finished.acquire();
            w=solution;
            k=0;curr^=1;
            ready.release();
        }
    }
    __attribute__((noinline)) void fit(Batch& b){
        alignas(64) float weight[B];
        for(int i=0;i<B;++i)weight[i]=pgMean(solution.dot(b.data[i]));
        stats.include(B,b.data,weight,b.t,1-B/horizon);
        stats.solve(solution,center,ridge);
        // A guard against loss of significance in degenerate long runs.
        for(float x:solution.v)if((std::bit_cast<u32>(x)&0x7fffffffu)>0x42800000u){
            solution=center;stats={};break;
        }
    }
};
