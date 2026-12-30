// Subsampled histogram decision forests (regression)
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>
#include <random>
#include <stdint.h>
#include <cassert>
using namespace std;
const int B=64;
extern "C" void quantize(int n, int d, const float*x, const float*thr, uint8_t*out){
    for(int i=0;i<n;i++) for(int j=0;j<d;j++){
        float v=x[(size_t)i*d+j];
        int p=0;
        for(int m=B/2;m;m>>=1) p+=(v>thr[j*B+p+m])*m;
        out[(size_t)i*d+j]=p;
    }
}
struct Node{int code; float v;};
struct TreeBuilder{
    int n,d,mtry,minleaf,maxdepth,npick,maxsamp;
    const uint8_t*x; const float*y,*wt,*thr;
    mt19937 rng;
    vector<Node> tree;
    int order[1024];
    int randomint(int end){return (uint64_t(rng())*uint32_t(end))>>32;}
    // row indexes are randomly ordered at the root
    void build(int *ix, int m, int depth){
        int id=tree.size(); tree.push_back({0,0});
        bool grow=(m>=minleaf*2 && depth<maxdepth);
        int k=grow?min(maxsamp,m):m;
        int st=m==k?0:randomint(m-k+1);
        float sy=0, sw=0, sv=0;
        for(int i=0;i<k;i++){
            int r=ix[i+st]; float a=y[r], w=wt[r]; sw+=w; sy+=a*w; sv+=a*a*w;
        }
        if(sw*sv-sy*sy<1e-6f*sw*sw) grow=false;
        float best=-1; int bf=-1, bj=-1;
        if(grow){
            for(int z=0;z<mtry;z++){
                swap(order[z],order[z+randomint(d-z)]);
                int f=order[z];
                const uint8_t* col=x+f;
                struct Hist{float a,w; int c;};
                Hist hist[B]={};
                for(int i=0;i<k;++i){
                    int r=ix[i+st]; int j=col[(size_t)r*d]; float w=wt[r];
                    hist[j].a+=w*y[r]; hist[j].w+=w; ++hist[j].c;
                }
                float a=0,w=0; int c=0;
                int ns=m==k?minleaf:max(4,int((float)minleaf*k/m));
                // When npick is nonzero, sample thresholds between nonempty bins.
                int nh=0, pick[16];
                if(npick){
                    for(int j=0;j<B;j++) if(hist[j].c) nh++;
                    if(nh<2) continue;
                    for(int i=0;i<npick;i++) pick[i]=1+randomint(nh-1);
                    pick[npick]=1000; sort(pick,pick+npick); nh=0;
                }
                int p=0;
                for(int j=0;j<B-1;j++) if(hist[j].c){
                    c+=hist[j].c; a+=hist[j].a; w+=hist[j].w;
                    if(npick){ ++nh; if(nh<pick[p]) continue; while(nh==pick[p]) p++; }
                    if(c<ns || k-c<ns || w<1.e-8f || sw-w<1.e-7f) continue;
                    float g=a*sw-w*sy; g=g*g/(w*(sw-w));
                    if(g>best){best=g;bf=f;bj=j;}
                }
            }
        }
        if(bf>=0){
            const uint8_t* col=x+bf;
            int u=partition(ix,ix+m,[=](int r){return col[(size_t)r*d]<=bj;})-ix;
            if(u>0 && u<m){
                build(ix,u,depth+1);
                tree[id]={int(((tree.size()-id)<<10)+bf),thr[bf*B+bj+1]};
                build(ix+u,m-u,depth+1);
                return;
            }
        }
        if(k!=m){
            sy=sw=0;
            for(int i=0;i<m;i++){int r=ix[i];sw+=wt[r];sy+=wt[r]*y[r];}
        }
        tree[id].v=sy/max(1e-10f,sw);
    }
};
extern "C" int fit_tree(int seed,int n,int d,int ntake,int mtry,int minleaf,int maxdepth,int npick,int maxsamp,
 const uint8_t*x,const float*y,const float*w,const float*thr, Node *out, int nout){
    TreeBuilder b; b.n=n; b.d=d; b.mtry=mtry; b.minleaf=minleaf; b.maxdepth=maxdepth; b.npick=npick; b.maxsamp=maxsamp;
    b.x=x; b.y=y; b.wt=w; b.thr=thr; b.rng.seed(seed);
    vector<int> ix(n); iota(ix.begin(),ix.end(),0); iota(b.order,b.order+d,0);
    for(int i=0;i<ntake;i++) swap(ix[i],ix[i+b.randomint(n-i)]);
    b.build(ix.data(),ntake,0);
    assert(nout>=(int)b.tree.size());
    memcpy(out,b.tree.data(),sizeof(Node)*b.tree.size());
    return b.tree.size();
}
extern "C" void predict(int n,int d,int ntrees,const float*x,const int*offsets,const Node*nodes,float*out){
    for(int i=0;i<n;i++) out[i]=0;
    // Predict in tiles
    for(int j=0;j<n;j+=256){
        int end=min(n,j+256);
        for(int t=0;t<ntrees;t++){
            const Node* root=nodes+offsets[t];
            for(int i=j;i<end;i++){
                const float* xx=x+(size_t)i*d;
                const Node* k=root;
                while(k->code){
                    unsigned int s=k->code;
                    k+=xx[s&1023]>k->v?(s>>10):1;
                }
                out[i]+=k->v;
            }
        }
    }
    for(int i=0;i<n;i++) out[i]*=1.f/ntrees;
}
#ifdef __AVX2__
#include <immintrin.h>
#endif
#ifdef __AVX512F__
template<int A,int TILE> void fast(int n,int d,int nt,const float*x,const int*offsets,const Node*nodes,float*out){
    for(int i=0;i<n;i++) out[i]=0;
    __m512i offs=_mm512_mullo_epi32(_mm512_set1_epi32(d),_mm512_set_epi32(15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0));
    for(int j=0;j<n;j+=TILE){
        int end=min(n,j+TILE);
        for(int t=0;t<nt;t++){
            const Node* root=nodes+offsets[t];
            for(int i=j;i<end;i+=16*A){
                __m512i code[A],pos[A];__m512 val[A];__mmask16 active[A],keep[A];
                const float* base=x+i*d;
                #pragma GCC unroll 4
                for(int k=0;k<A;k++){
                    pos[k]=_mm512_setzero_si512();
                    val[k]=_mm512_set1_ps(root->v);code[k]=_mm512_set1_epi32(root->code);
                    active[k]=keep[k]=(1<<min(16,max(0,end-i-16*k)))-1;
                    if(!root->code)active[k]=0;
                }
                unsigned any=1;
                while(any){
                    any=0;
                    #pragma GCC unroll 4
                    for(int k=0;k<A;k++){
                        auto s=code[k];
                        __m512i ind=_mm512_add_epi32(offs,_mm512_and_si512(s,_mm512_set1_epi32(1023)));
                        __m512 v=_mm512_mask_i32gather_ps(_mm512_setzero_ps(),active[k],ind,base+min(16*k,end-i)*d,4);
                        __mmask16 test=_mm512_cmp_ps_mask(v,val[k],_CMP_GT_OQ);
                        __m512i step=_mm512_mask_blend_epi32(test,_mm512_set1_epi32(1),_mm512_srli_epi32(s,10));
                        pos[k]=_mm512_mask_add_epi32(pos[k],active[k],pos[k],step);
                        code[k]=_mm512_mask_i32gather_epi32(code[k],active[k],pos[k],root,8);
                        val[k]=_mm512_mask_i32gather_ps(val[k],active[k],pos[k],&root->v,8);
                        active[k]=active[k]&_mm512_cmpneq_epi32_mask(code[k],_mm512_setzero_si512());
                        any|=active[k];
                    }
                }
                #pragma GCC unroll 4
                for(int k=0;k<A;k++)_mm512_mask_storeu_ps(out+i+min(16*k,end-i),keep[k],_mm512_add_ps(_mm512_maskz_loadu_ps(keep[k],out+i+min(16*k,end-i)),val[k]));
            }
        }
    }
    for(int i=0;i<n;i++)out[i]*=1.f/nt;
}
#endif
extern "C" void predict_vec(int n,int d,int nt,const float*x,const int*offsets,const Node*nodes,float*out){
#ifdef __AVX512F__
    fast<3,288>(n,d,nt,x,offsets,nodes,out);
#else
    predict(n,d,nt,x,offsets,nodes,out);
#endif
}
