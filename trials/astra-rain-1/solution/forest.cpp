#include <algorithm>
#include <array>
#include <vector>
#include <cstdio>
#include <cmath>
#include <random>
#include <numeric>
#include <cstring>
#include <stdint.h>
using namespace std;
using u8=uint8_t;
const int levels[]={16,74,133,160,181,219};
constexpr int K=6;
struct Node {uint16_t f,c;int next;};
struct Probs {float p[8];};
struct Counts {
    int n[8];
    inline void operator+=(const Counts &rhs){for(int i=0;i<8;i++)n[i]+=rhs.n[i];}
    inline int sum()const{int s=0;for(int i=0;i<K+1;i++)s+=n[i];return s;}
};
struct Row {int i,y;};
struct Grow {
    int F,mtry,minleaf,maxdepth;
    const u8 *x,*label;
    Node *tree; Probs *leaves;
    const float *weights;
    float *fi;int countNodes=1,countLeaves=0;
    mt19937 rng;
    vector<int> pool;
    vector<Counts> hist;
    int rule,protect;
    float smooth;
    Grow(const u8*x,const u8*y,int dim,Node*t,Probs*l,int seed,int mtry,int ml,int md,int ent,int pr,float sm,const float*w,const int*features,int nf,float*fi):F(dim),mtry(min(mtry,nf)),minleaf(ml),maxdepth(md),x(x),label(y),tree(t),leaves(l),weights(w),fi(fi),rng(seed),pool(features,features+nf),hist(mtry*256),rule(ent),protect(pr),smooth(sm){}
    inline int uniform_index(int n){return ((uint64_t)rng()*n)>>32;}
    void build(const int *samples,int n){
        array<int,256> map{};
        for(int j=0;j<256;j++)for(int k=0;k<K;k++)map[j]+=j>=levels[k];
        vector<Row> r(n);
        for(int i=0;i<n;i++)r[i]={samples[i],map[label[samples[i]]]};
        split(0,r.data(),n,0,nullptr);
    }
    // Use the cumulative counts of seven ordinal classes to measure
    // reduction in the six weighted binary variances at a candidate split.
    void split(int at,Row *r,int n,int d,const Probs*parent){
        Counts count{};double sy=0;
        for(int i=0;i<n;i++){count.n[r[i].y]++;sy+=label[r[i].i];}
        int pos[8]={};
        Probs leaf{};
        for(int j=K-1;j>=0;j--){
            pos[j]=pos[j+1]+count.n[j+1];
            leaf.p[j]=float(pos[j])/n;
        }
        leaf.p[K]=float(sy/n);
        Probs pred=leaf;
        if(parent){
            float alpha=smooth/(n+smooth);
            for(int j=0;j<K+1;j++)pred.p[j]+=(parent->p[j]-pred.p[j])*alpha;
        }
        int feat=-1,cut=-1;
        float best=.0001f;
        if(d<maxdepth && n>=minleaf*2 && *max_element(count.n,count.n+K+1)<n){
            for(int j=0;j<mtry;j++)swap(pool[j],pool[j+uniform_index(pool.size()-j)]);
            // Give the lead time extra chances to be in the feature set.
            if(protect && uniform_index(100)<protect && find(pool.begin(),pool.begin()+mtry,0)==pool.begin()+mtry){
                auto it=find(pool.begin()+mtry,pool.end(),0);
                if(it!=pool.end())swap(*it,pool[0]);
            }
            memset(hist.data(),0,sizeof(Counts)*256*mtry);
            for(int i=0;i<n;i++){
                if(i+8<n)__builtin_prefetch(x+size_t(F)*r[i+8].i);
                const u8*ex=x+size_t(F)*r[i].i;int y=r[i].y;
                for(int h=0;h<mtry;h++)hist[h*256+ex[pool[h]]].n[y]++;
            }
            // Positive rule: try a random subset of cuts (by rank).
            // Negative rule: increase relative weight of rare responses.
            int cuts=rule>0?rule:0;
            float coeff[K];
            for(int j=0;j<K;j++){
                float p=leaf.p[j];
                coeff[j]=weights[j];
                if(rule<0)coeff[j]/=sqrt(.006f+p*(1-p));
            }
            for(int h=0;h<mtry;h++){
                int lim=0;
                if(cuts)lim=uniform_index(max(1,(n-minleaf*2)/cuts))+minleaf;
                Counts lc{};
                for(int t=0;t<255;t++){
                    const Counts &row=hist[h*256+t];
                    if(!row.sum())continue;
                    lc+=row;
                    int nl=lc.sum(),nr=n-nl;
                    if(nl<minleaf)continue;
                    if(nr<minleaf)break;
                    if(lim){
                        if(nl<lim)continue;
                        int skip=max(1,(n-2*minleaf)/cuts);lim=nl+uniform_index(skip*2)+1;
                    }
                    int l=0;float gain=0;
                    for(int j=K-1;j>=0;j--){
                        l+=lc.n[j+1];
                        float diff=l-nl*leaf.p[j];
                        gain+=coeff[j]*diff*diff;
                    }
                    gain*=float(n)/(float(nl)*nr);
                    if(gain>best)best=gain,feat=pool[h],cut=t;
                }
            }
        }
        if(feat==-1){tree[at]={65535,0,countLeaves}; leaves[countLeaves++]=pred;return;}
        fi[feat]+=best;
        auto p=partition(r,r+n,[&](const Row&v){return x[size_t(v.i)*F+feat]<=cut;});
        int left=countNodes;countNodes+=2;
        tree[at]={uint16_t(feat),uint16_t(cut),left};
        split(left,r,p-r,d+1,&pred);
        split(left+1,p,n-(p-r),d+1,&pred);
    }
};
struct Tree {vector<Node> nodes;vector<Probs> leaves;};
extern "C" void grow(Tree**out,const u8*x,const u8*y,int dim,const int *samples,int n,int seed,int mtry,int ml,int md,int ent,int pr,float sm,const float*w,const int*features,int nf,float*fi){
    Tree*t=new Tree;
    t->nodes.resize(2*n/ml+1);t->leaves.resize(n/ml+1);
    Grow g(x,y,dim,t->nodes.data(),t->leaves.data(),seed,mtry,ml,md,ent,pr,sm,w,features,nf,fi);
    g.build(samples,n);
    t->nodes.resize(g.countNodes);t->leaves.resize(g.countLeaves);
    t->nodes.shrink_to_fit();t->leaves.shrink_to_fit();
    *out=t;
}
extern "C" void freeTree(Tree*t){delete t;}
extern "C" void infer(const Tree* const *trees,int nt,const u8 *data,int n,int dim,float*res){
    const int BS=512;
    for(int i=0;i<n;i+=BS){
        int ni=min(n-i,BS);
        Probs *o=(Probs*)(res+8*i);
        memset(o,0,sizeof(Probs)*ni);
        for(int h=0;h<nt;h++){
            auto tree=trees[h];const Node*nodes=tree->nodes.data();
            const u8*x=data+size_t(i)*dim;
            for(int j=0;j<ni;j++,x+=dim){
                const Node*node=nodes;
                while(node->f!=65535)node=&nodes[node->next+(x[node->f]>node->c)];
                const Probs&v=tree->leaves[node->next];
                for(int k=0;k<8;k++)o[j].p[k]+=v.p[k];
            }
        }
        for(int j=0;j<ni;j++)for(int k=0;k<8;k++)o[j].p[k]/=nt;
    }
}
