#include <algorithm>
#include <random>
#include <cmath>
#include <vector>
using namespace std;

extern "C" void partition_mc(int n,const float* logw,const int* neighbors,const float* cum,int chains,int sweeps,unsigned int seed,float* out) {
    mt19937 rng(seed);
    vector<int> ord(n),pos(n);
    iota(ord.begin(),ord.end(),0);
    const float inc=1.f/(chains*sweeps);
    auto coin=[&](){return (rng()+.5f)*2.32830643654e-10f;};

    const int k=16;
    for(int rep=0;rep<chains;rep++){
        shuffle(ord.begin(),ord.end(),rng);
        for(int r=0;r<n;r++)pos[ord[r]]=r;
        for(int sw=0;sw<sweeps+100;sw++){
            for(int t=0;t<n;t++){
                int a=rng()%n;
                int pa=pos[a]; int u=pa-pa%5;
                int c=ord[u+(pa+1+rng()%4)%5];
                float h=1;int b;
                if(rng()%2==0){
                    b=rng()%n;
                } else {
                    // biased proposal mixed with uniform to cover low weight edges
                    const int* nb=neighbors+a*k;
                    const float* cc=cum+a*k;
                    float z=coin();
                    b=rng()%n;
                    float hb=.5f/n,hc=.5f/n;
                    if(z<cc[k-1])b=nb[lower_bound(cc,cc+k,z)-cc];
                    for(int j=0;j<k;j++){
                        if(nb[j]==b)hb+=cc[j]-(j?cc[j-1]:0.f);
                        if(nb[j]==c)hc+=cc[j]-(j?cc[j-1]:0.f);
                    }
                    h=hc/hb;
                }
                int v=pos[b]/5*5;
                if(v==u)continue;
                const float *wb=logw+n*b,*wc=logw+n*c;
                float diff=0;
                for(int j=0;j<5;j++){
                    int x=ord[u+j],y=ord[v+j];
                    if(x!=c)diff+=wb[x]-wc[x];
                    if(y!=b)diff+=wc[y]-wb[y];
                }
                if(expf(diff)*h>coin()){
                    swap(ord[pos[b]],ord[pos[c]]);swap(pos[b],pos[c]);
                }
            }
            if(sw>=100){

                for(int i=0;i<n;i+=5)for(int j=i;j<i+5;j++)for(int l=i;l<j;l++){
                    int x=ord[j],y=ord[l];
                    out[min(x,y)*n+max(x,y)]+=inc;
                }
            }
        }
    }
    for(int i=0;i<n;i++)for(int j=0;j<i;j++)out[i*n+j]=out[j*n+i];
}
