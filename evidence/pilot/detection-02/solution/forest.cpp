#include<bits/stdc++.h>
using namespace std;
struct Node{int col,c;float thr,value;};
struct Forest{
    int n,d; float* X,*y;Node* nodes;
    mt19937 r;int count=1;int minleaf,depth,trials;
    bool split(int *ind,int size,Node &node){
        const int cap=1600;int m=min(size,cap),leaf=size<=cap?minleaf:max(4,m*minleaf/size);
        float gain=0,fx[cap],fy[cap];double total=0;
        for(int i=0;i<m;i++)total+=fy[i]=y[ind[i]];
        for(int j=0;j<trials;j++){
            int k=r()%d;for(int i=0;i<m;i++)fx[i]=X[ind[i]*d+k];
            auto q=minmax_element(fx,fx+min(m,24));float a=*q.first,b=*q.second;
            if(b-a<1.e-10f)continue;
            const int B=20;
            float dl=(b-a)*(.05f*r()/UINT32_MAX);a-=dl;
            float scale=B/(b-a);float hist[B]={};int cnt[B]={};
            for(int i=0;i<m;i++){
                int l=clamp(int((fx[i]-a)*scale),0,B-1);
                cnt[l]++;hist[l]+=fy[i];
            }
            float l=0;int s=0;
            for(int t=0;t<B-1;t++){
                if(!cnt[t])continue;
                s+=cnt[t];l+=hist[t];
                if(s>=leaf&&m-s>=leaf){
                    float v=l-s*float(total/m);v=v*v/(s*(m-s));
                    if(v>gain){gain=v;node.col=k;node.thr=a+(t+1)/scale;}
                }
            }
        }
        return gain>1.e-11f;
    }
    void grow(int* ind,int size,int t,int lev){
        double s=0,ss=0;
        for(int i=0;i<size;i++){float a=y[ind[i]];s+=a;ss+=a*a;}
        auto &a=nodes[t];a.c=0;a.value=s/size;
        if(lev>=depth||size<minleaf*2||ss*size-s*s<1.e-6||!split(ind,size,a))return;
        int l=partition(ind,ind+size,[&](int i){return X[i*d+a.col]<a.thr;})-ind;
        if(l<minleaf||size-l<minleaf)return;
        int c=a.c=count;count+=2;
        grow(ind,l,c,lev+1);grow(ind+l,size-l,c+1,lev+1);
    }
};
extern "C" int trainrf(int n,int d,float*x,float*y,Node*nodes,int seed,int m,int*id,int leaf,int depth,int trials){
    Forest a{n,d,x,y,nodes};a.r.seed(seed);a.minleaf=leaf;a.depth=depth;a.trials=trials;
    a.grow(id,m,0,0);return a.count;
}
extern "C" void predrf(int n,int d,float*x,float*out,int nt,Node** trees){
    for(int i=0;i<n;i++,x+=d){
        float s=0;
        for(int k=0;k<nt;k++){
            auto a=trees[k];
            while(a->c)a=trees[k]+a->c+(x[a->col]>=a->thr);
            s+=a->value;
        }
        out[i]=s/nt;
    }
}
