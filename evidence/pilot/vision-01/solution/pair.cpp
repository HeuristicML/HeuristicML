#include <cmath>
#include <algorithm>
#include <vector>
using namespace std;

// Pair features using unigram prevalence, cross-caption agreement and co-occurrence
extern "C" void featurize(int n,int k,int d, const int *x, const int *a,const int *b,
         const float *p,const float *same,const float *lift,float *out){
   vector<float> score(d);
   for(int j=0;j<d;j++)score[j]=logf(max(.00001f,same[j])/p[j]);
   for(int i=0;i<n;i++,out+=40){
      float feats[2][20]{};
      for(int h=0;h<2;h++){
         const int *u=x+k*(h?a[i]:b[i]);const int *v=x+k*(h?b[i]:a[i]);
         float l=0,conf=0,best=0,common=0,miss=0,num=0,sum=0,pr=0,total=0,minbest=10,maxbest=0,ns=0;
         float neg=0,neg2=0,gap=0,avg=0,tr=0,tp=0;
         for(int j=0;j<k&&u[j]>=0;j++){
            int w=u[j];
            float mx=0,big=0,tot=0; int count=0;bool match=false;float m=-10.f;
            for(int r=0;r<k&&v[r]>=0;r++){
               int t=v[r];if(w==t){match=true;continue;}
               float y=lift[w*d+t];
               if(y>mx){big=mx;mx=y;}else big=max(big,y);
               m=max(m,y);tot+=y; count++;
            }
            l+=1;
            float s=max(.01f,score[w]);sum+=s;pr+=same[w];
            if(match){
               common+=s;best=max(best,s);num+=1;
               conf+=same[w];tr+=s*s;tp-=logf(p[w]);
            }else{
               miss+=s;total+=mx; minbest=min(minbest,mx);maxbest=max(maxbest,mx);
               ns+=big;neg+=s*expf(-mx);neg2+=same[w]*expf(-mx);gap=max(gap,same[w]*expf(-mx));
               avg+=tot/(.001f+count);
            }
         }
         float f[]={l,sum,pr,common,best,num,conf,tr,tp,miss,common/(.4f+sum),conf/(.1f+pr),
                         total,minbest,maxbest,ns,neg,neg2,gap,avg};
         copy_n(f,20,feats[h]);
      }
      for(int j=0;j<20;j++){out[j]=(feats[0][j]+feats[1][j])*.5f;out[j+20]=abs(feats[0][j]-feats[1][j]);}
   }
}

#include <cstdint>
#include <numeric>
// Rank fusion. Each row introduces three nested decision thresholds. In
// turn a desired column order implies inequalities between thresholds of
// different rows. Keep them in order of priority, subject to acyclicity.
struct Bits {
    vector<uint64_t> b;
    Bits(int n):b((n+63)/64){}
    inline bool test(int i)const{return b[i>>6]>>(i&63)&1;}
    inline void set(int i){b[i>>6]|=1ull<<(i&63);}
    inline void join(const Bits &o){for(size_t j=0;j<b.size();j++)b[j]|=o.b[j];}
    inline int count()const{int n=0;for(auto a:b)n+=__builtin_popcountll(a);return n;}
    template<typename F> void diff(const Bits &o,F f){
        for(unsigned i=0;i<b.size();i++){
            uint64_t a=b[i]&~o.b[i];
            while(a){int j=__builtin_ctzll(a);f(i*64+j);a=a&(a-1);}
        }
    }
};
struct DAG {
    vector<Bits> up,down;
    DAG(int n):up(n,Bits(n)),down(n,Bits(n)){
        for(int i=0;i<n;i++){up[i].set(i);down[i].set(i);}
    }
};
// A descendant-ancestor set must be updated at both ends.
static inline bool arc(DAG &g,int a,int b){
    if(g.down[a].test(b))return true;
    if(g.up[a].test(b))return false;
    Bits old=g.down[a];
    g.up[a].diff(g.up[b],[&](int i){g.down[i].join(g.down[b]);});
    g.down[b].diff(old,[&](int i){g.up[i].join(g.up[a]);});
    return true;
}
struct Edge{int a,b;float cost;};
static inline int band(int k){return (k>=1)+(k>=5)+(k>=10);}
extern "C" int rankmerge(int m,int n,const float *R,const float *T,float *out,float scale){
    vector<int> rb(m*n),cb(m*n),rank(m*n),order(max(m,n));
    DAG g(m*3);
    for(int i=0;i<m;i++){
        iota(order.begin(),order.begin()+n,0);
        partial_sort(order.begin(),order.begin()+10,order.begin()+n,[&](int a,int b){return R[i*n+a]>R[i*n+b];});
        for(int j=0;j<n;j++)rb[order[j]*m+i]=band(j);
        arc(g,3*i,3*i+1);arc(g,3*i+1,3*i+2);
    }
    vector<Edge> edges;
    for(int j=0;j<n;j++){
        const float *t=T+j*m;
        auto h=rank.data()+j*m;
        iota(h,h+m,0);sort(h,h+m,[&](int a,int b){return t[a]>t[b];});
        for(int k=0;k<m;k++)cb[j*m+h[k]]=band(k);
        float sum=0;
        for(int k=0;k<m;k++)sum+=expf(scale*(t[k]-t[h[0]]));
        for(int k=0;k<10;k++){
            int a=h[k],p=rb[j*m+a]; if(p==0)continue;
            float e=expf(scale*(t[a]-t[h[0]]));
            for(int b=0;b<m;b++){
                int q=rb[j*m+b];if(q==3||cb[j*m+b]<=band(k))continue;
                float cost=(cb[j*m+b]-band(k))*(e-expf(scale*(t[b]-t[h[0]])))/sum;
                edges.push_back({3*a+p-1,3*b+q,cost});
            }
        }
    }
    sort(edges.begin(),edges.end(),[](const Edge &a,const Edge &b){return a.cost>b.cost;});
    int lost=0;
    for(auto e:edges)lost+=!arc(g,e.a,e.b);
    vector<int> level(3*m);
    for(int i=0;i<3*m;i++)level[i]=g.down[i].count();
    // Among feasible candidates for the next column result take the one
    // with highest column score. Stop after the top sets are determined.
    vector<float> low(m),high(m);vector<int> ok(m);
    for(int j=0;j<n;j++){
        auto h=rank.data()+j*m;
        for(int i=0;i<m;i++){
            int p=rb[j*m+i];
            high[i]=p==0?3*m+1:level[3*i+p-1];
            low[i]=p==3?0:level[3*i+p];ok[i]=1;
        }
        float lim=3*m+1;
        for(int k=0;k<10;k++){
            float bound=*max_element(low.begin(),low.end());
            int r=0;
            while(r<m&&(!ok[h[r]]||high[h[r]]<=bound))r++;
            if(r==m)return -1;
            int a=h[r];ok[a]=0;
            out[a*n+j]=lim=min(lim,high[a])-.02f;
            low[a]=-1;
        }
        for(int i=0;i<m;++i)if(ok[i]){
            float d=min(lim,high[i])-low[i];
            float w=1.f/(1.f+expf(-T[j*m+i]*.45f));
            out[i*n+j]=low[i]+d*(.05f+.90f*w);
        }
    }
    return lost;
}
