#include <algorithm>
#include <vector>
#include <array>
#include <cmath>
#include <random>
using namespace std;
using five=array<int,5>;
using ten=array<int,10>;
// Heat bath sampler for 5-element blocks with given pair affinities.
// Gibbs updates condition on assignments except inside a union of two blocks.
struct Blocks {
    vector<ten> cuts;
    vector<array<int,20>> inside;
    Blocks(){
        for(int s=1;s<1023;s+=2)if(__builtin_popcount(s)==5){
            ten c;int a=0,b=5;
            for(int i=0;i<10;i++)c[(s>>i&1)?a++:b++]=i;
            cuts.push_back(c);
            array<int,20> idx;int k=0;
            for(int i=0;i<10;i++)for(int j=0;j<i;j++)if((s>>i&1)==(s>>j&1))idx[k++]=i*(i-1)/2+j;
            inside.push_back(idx);
        }
    }
};
struct Sampler {
    mt19937 rng;
    const int n;
    const float *L,*prop;
    vector<int> group;
    vector<five> partition;
    vector<discrete_distribution<int>> proposal;
    float mean;
    const Blocks &B;
    Sampler(int n_,const float* E,const float* probs,const float* cdf,int m,int seed,const Blocks& b):rng(seed),n(n_),L(E),prop(probs),group(n),partition(n/5),B(b){
        vector<int> order(n);for(int i=0;i<n;i++)order[i]=i;
        shuffle(order.begin(),order.end(),rng);
        for(int j=0;j<n;j++)partition[j/5][j%5]=order[j],group[order[j]]=j/5;
    }
    void step(int p,int q,float temp){
        if(p==q)return;
        ten items;
        copy(partition[p].begin(),partition[p].end(),items.begin());
        copy(partition[q].begin(),partition[q].end(),items.begin()+5);
        float Lij[45],Pij[45],total=0.;
        for(int i=0,k=0;i<10;i++)for(int j=0;j<i;j++){
            int h=items[i]*n+items[j];
            Lij[k]=L[h];Pij[k]=prop[h];total+=Pij[k];k++;
        }
        // weights = partition energy and frequency of selecting the two blocks
        float F[126],W[126],peak=-1.e30f;
        for(int h=0;h<126;h++){
            auto &ids=B.inside[h];
            float s=0.,u=0.;
            for(int k=0;k<20;k++){
                s+=Lij[ids[k]];u+=Pij[ids[k]];
            }
            F[h]=s*temp;W[h]=max(total-u,1.e-6f);peak=max(peak,F[h]);
        }
        float all=0;
        for(int i=0;i<126;i++)all+=(F[i]=W[i]*expf(F[i]-peak));
        float a=generate_canonical<float,24>(rng)*all;
        int choice=0;
        while(choice<125&&(a-=F[choice])>0)choice++;
        auto &cut=B.cuts[choice];
        for(int i=0;i<10;i++){
            int x=items[cut[i]],g=i>=5?q:p;
            group[x]=g;partition[g][i%5]=x;
        }
    }
};
extern "C" void sample_blocks(const float* L,const float* prop,const int* draws,int len,int seed,int n,int burn,int reps,int skip,float* counts){
    Blocks B;
    Sampler A(n,L,prop,nullptr,0,seed,B);
    int d=0;
    for(int it=0;it<burn+reps;it++){
        float temp=it<burn?.9f+.1f*it/burn:1.f;
        for(int k=0;k<skip;k++){
            int v=draws[d++];
            A.step(A.group[v/n],A.group[v%n],temp);
        }
        if(it>=burn)for(auto& row:A.partition){
            for(int i:row)for(int j:row)if(i!=j)counts[i*n+j]+=1;
        }
    }
}
