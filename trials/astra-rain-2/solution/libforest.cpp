#include <algorithm>
#include <cmath>
#include <vector>
#include <random>
#include <numeric>
#include <cassert>
#include <cstdint>
using namespace std;

// A probabilistic, multi-target CART-style random forest for ordinal outcomes.
using byte_t=uint8_t;
const int NOUT=8;
struct Vec {
    float v[NOUT];
    inline void add(const Vec &a) {
        for(int i=0;i<NOUT;i++) v[i]+=a.v[i];
    }
};
struct Node {
    int f; // -1 at leaves
    int th;
    int child; // left child, or leaf index
    int count;
};

namespace {
struct Tree {
    mt19937 rng;
    int leafsize, maxlevel, mtry, probe;
    int d;
    const byte_t* x;
    const byte_t* y;
    vector<int> candidates;
    Vec val[256], cost;
    int nt=0,nl=0;
    Node* nodes;
    Vec* leaves;
    int capacity;
    double* imp;
    Tree(int seed):rng(seed){}

    // Value of a split from squared-error reduction. First six outputs are
    // indicators, so this is also a weighted Gini criterion.
    inline double score(Vec &l, Vec &all, int m) {
        float a=1.f/l.v[7], b=1.f/(m-l.v[7]);
        float res=0;
        for(int j=0;j<NOUT;j++) {
            float u=l.v[j], v=all.v[j]-u;
            res+=(u*u*a+v*v*b)*cost.v[j];
        }
        return res;
    }
    // Use the first probe samples to pick a split at large nodes
    // (indices are initially randomized by sampling). All samples
    // participate in the partition and in leaf probability estimates.
    void grow(int h, int *I, int n, int level) {
        Vec sum{};
        int f=-1,th=0;
        if(n>=2*leafsize && level<maxlevel && nt+2<=capacity) {
            int m=min(n,probe);
            for(int j=0;j<m;j++) sum.add(val[y[I[j]]]);
            float base=0;
            for(int j=0;j<NOUT;j++)base+=cost.v[j]*sum.v[j]*sum.v[j]/m;
            float best=base+1.e-4f;
            int minside=min(leafsize, max(8,(int)ceil(leafsize*m/(float)n)));
            int nc=min(d, mtry);
            for(int j=0;j<nc;j++) {
                int z=j+rng()%(d-j); swap(candidates[z],candidates[j]);
                int g=candidates[j];
                Vec hist[256]={};
                int lo=255,hi=0;
                for(int l=0;l<m;l++) {
                    int i=I[l];int v=x[(size_t)i*d+g];
                    hist[v].add(val[y[i]]);
                    lo=min(lo,v);hi=max(hi,v);
                }
                Vec left{};
                for(int v=lo;v<hi;v++) if(hist[v].v[7]>0) {
                    left.add(hist[v]);
                    if(left.v[7]>=minside && m-left.v[7]>=minside) {
                        float q=score(left,sum,m);
                        if(q>best) { f=g; th=v; best=q; }
                    }
                }
            }
            if(f!=-1) {
                int* r=partition(I,I+n,[&](int i){return x[(size_t)i*d+f]<=th;});
                int k=r-I;
                if(k>=leafsize && k<=n-leafsize) {
                    imp[f]+=(best-base)*(double(n)/m);
                    int s=nt; nt+=2;
                    nodes[h]={f,th,s,n};
                    grow(s,I,k,level+1);
                    grow(s+1,r,n-k,level+1);
                    return;
                }
            }
        }
        Vec a{};for(int j=0;j<n;j++) a.add(val[y[I[j]]]);
        for(auto &v:a.v) v/=n;
        nodes[h]={-1,0,nl,n}; leaves[nl++]=a;
    }
};
}

extern "C" int fit_tree(int d, const byte_t* x, const byte_t* y, int* indices, int n,
                  int seed, int leafsize, int maxlevel, int mtry, int probe,
                  const float* cost, Node* nodes, Vec* leaves, int capacity,double* imp) {
    Tree tr(seed); tr.x=x;tr.y=y;tr.d=d; tr.nodes=nodes; tr.leaves=leaves; tr.capacity=capacity;
    tr.leafsize=leafsize;tr.maxlevel=maxlevel;tr.mtry=mtry;tr.probe=probe;tr.imp=imp;
    tr.candidates.resize(d);iota(tr.candidates.begin(),tr.candidates.end(),0);
    int th[6]={16,74,133,160,181,219};
    for(int i=0;i<256;i++) {
        for(int j=0;j<6;j++)tr.val[i].v[j]=float(i>=th[j]);
        tr.val[i].v[6]=i/255.f;
        tr.val[i].v[7]=1;
    }
    for(int j=0;j<NOUT;j++)tr.cost.v[j]=cost[j];
    tr.nt=1;
    tr.grow(0,indices,n,0);
    return tr.nt;
}

struct Compact {
    uint16_t f;
    uint16_t th;
    int child;
};

// Several queries in flight to reduce pointer chasing latency

template<int K>
static void flat(int d,const byte_t* __restrict__ x,int n,int nt,const int* offsets, const Compact* __restrict__ nodes, const float* __restrict__ leaves, float* __restrict__ out, int depth) {
    for(int j=0;j<nt;j++){
        auto tr=nodes+offsets[j]; auto b=leaves+offsets[j]*8;
        for(int i=0;i<n;i+=K){
            const byte_t* xx=x+(size_t)i*d;
            if(i+K<=n){
                int id[K]={};
                for(int s=0;s<depth;s++) {
                    #pragma GCC unroll 16
                    for(int r=0;r<K;r++){
                        const Compact& v=tr[id[r]];
                        id[r]=v.child+(xx[r*d+v.f]>v.th);
                    }
                }
                for(int r=0;r<K;r++)for(int k=0;k<8;k++)out[(i+r)*8+k]+=b[id[r]*8+k];
            } else {
                for(int r=0;r<n-i;r++){
                    int id=0;
                    for(int s=0;s<depth;s++){
                        const Compact& v=tr[id];
                        id=v.child+(xx[r*d+v.f]>v.th);
                    }
                    for(int k=0;k<8;k++)out[(i+r)*8+k]+=b[id*8+k];
                }
            }
        }
    }
}

extern "C" void predict(int d,const byte_t* x,int n,int nt,const int* offsets, const Compact* nodes,const float* leaves,float* out,int depth){
    return flat<8>(d,x,n,nt,offsets,nodes,leaves,out,depth);
}
