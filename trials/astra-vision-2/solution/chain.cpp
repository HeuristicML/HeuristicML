#include <random>
#include <array>
#include <algorithm>
#include <cmath>
#include <vector>
using namespace std;
using five=array<int,5>;
using ten=array<int,10>;

// Two-image heat bath move with informative proposal. The partition likelihood is
// built from image-caption and caption pair potentials. Include the probability
// of proposing the given unordered pair of images in the conditional law.
struct Chain {
    int n; // num captions
    mt19937 gen;
    const float *visual,*text,*prop;
    vector<five> bags;
    vector<int> owner;
    ten cuts[126];
    array<int,20> same[126];
    Chain(int N,int seed,const float* S,const float* A,const float* B):n(N),gen(seed),visual(S),text(A),prop(B),bags(n/5),owner(n){
        for(int i=0;i<n;i++)owner[i]=i/5;
        shuffle(owner.begin(),owner.end(),gen);
        vector<int> t(n/5);
        for(int j=0;j<n;j++)bags[owner[j]][t[owner[j]]++]=j;
        for(int s=1,h=0;s<1023;s+=2)if(__builtin_popcount(s)==5){
            int a=0,b=5;
            for(int i=0;i<10;i++)cuts[h][(s>>i&1)?a++:b++]=i;
            int k=0;
            for(int i=0;i<10;i++)for(int j=0;j<i;j++)if((s>>i&1)==(s>>j&1))same[h][k++]=i*(i-1)/2+j;
            h++;
        }
    }
    void step(int p,int q,float temp){
        if(p==q)return;
        int m[10];
        copy(bags[p].begin(),bags[p].end(),m);copy(bags[q].begin(),bags[q].end(),m+5);
        float L[45];
        for(int i=0,k=0;i<10;i++)for(int j=0;j<i;j++)L[k++]=text[m[i]*n+m[j]];
        float D[10],W[10],d0=0.,w0=0.,w1=0.;
        for(int i=0;i<10;i++){
            int a=p*n+m[i],b=q*n+m[i];
            D[i]=visual[a]-visual[b];d0+=D[i];
            W[i]=prop[b]-prop[a];w0+=prop[a];w1+=prop[b];
        }
        float e[256],w[256],best=-1.e8f;
        for(int h=0;h<126;h++){
            float l=0,d=0,r=0;
            for(int k:same[h])l+=L[k];
            for(int j=0;j<5;j++){int i=cuts[h][j];d+=D[i];r+=W[i];}
            e[h]=(l+d)*temp;e[h+126]=(l+d0-d)*temp;
            w[h]=w0+r;w[h+126]=w1-r;
            best=max(best,max(e[h],e[h+126]));
        }
        float all=0;
        for(int i=0;i<252;i++)all+=(e[i]=max(1.e-6f,w[i])*expf(e[i]-best));
        float r=all*generate_canonical<float,24>(gen);int a=0;
        while(a<251&&(r-=e[a])>0)a++;
        if(a>=126){swap(p,q);a-=126;}
        for(int j=0;j<10;j++){
            int g=j<5?p:q,t=m[cuts[a][j]];
            bags[g][j%5]=t;owner[t]=g;
        }
    }
};
extern "C" void sample_chain(const float* S,const float* A,const float* prop,const int* draws,int seed,int n,int burn,int reps,int skip,float* counts,float* co){
    Chain C(n,seed,S,A,prop);
    int d=0;
    for(int it=0;it<burn+reps;it++){
        float temp=it<burn?.7f+.3f*it/burn:1.f;
        for(int k=0;k<skip;k++){
            int v=draws[d++];
            C.step(v/n,C.owner[v%n],temp);
        }
        if(it>=burn){
            for(int i=0;i<n/5;i++)for(int j:C.bags[i]){
                counts[i*n+j]+=1.f;
                if(co)for(int k:C.bags[i])if(k!=j)co[j*n+k]+=1.f;
            }
        }
    }
}
