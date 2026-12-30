#include <vector>
#include <random>
#include <algorithm>
#include <cmath>
#include <utility>
using namespace std;
// Approximate probability that at least one of t[0..k) occurs.
// Give each potential occurrence its expected fractional credit in that case,
// using a conditional-independence model given that this one occurs.
static double utility(const int* t,int k,const float* weight,const float* Q,int B,float expo,int type){
    float v=0.;
    for(int j=0;j<k;j++){
        int a=t[j];auto q=Q+a*B;
        float f=1.f;
        if(type==0){
            // integral over [0,1] of the conditional generating polynomial
            float i0=1.f,i1=1.f,i2=1.f,i3=1.f;
            for(int z=0;z<k;z++)if(z!=j){
                float p=q[t[z]];
                i0*=1.f-.069431844f*p;i1*=1.f-.33000948f*p;
                i2*=1.f-.66999052f*p;i3*=1.f-.93056816f*p;
            }
            f=(i0+i3)*.17392742f+(i1+i2)*.32607258f;
        }else if(type==1){
            for(int z=0;z<k;z++)if(weight[t[z]]>weight[a])f*=1.f-q[t[z]];
        }else{
            float maxp=0.f;for(int z=0;z<k;z++)if(weight[t[z]]>weight[a])maxp=max(maxp,q[t[z]]);
            f=1.f-maxp;
        }
        v+=weight[a]*(expo==1.f?f:powf(f,expo));
    }
    return v;
}

struct Order {
    const int *ids;
    const float *wr,*wc,*Q;
    double* out;
    int N,M,B;
    float expo,column;
    int type;
    vector<vector<int>> R,C;
    vector<int> items;
    vector<double> floor;
    Order(const int *ids_,const int* others,const float* wr_,const float* wc_,const float* q,double* S,int n,int m,int b,float ex,float c,int ty):
        ids(ids_),wr(wr_),wc(wc_),Q(q),out(S),N(n),M(m),B(b),expo(ex),column(c),type(ty),R(n),C(m),floor(n){
        for(int i=0;i<N;i++){
            for(int j=0;j<B;j++){
                R[i].push_back(j);items.push_back(i*B+j);
                C[ids[i*B+j]].push_back(i);
            }
            sort(R[i].begin(),R[i].end(),[&](int a,int z){return S[i*M+ids[i*B+a]]>S[i*M+ids[i*B+z]];});
            floor[i]=S[i*M+ids[i*B+R[i].back()]];
        }
        for(int j=0;j<M;j++){
            auto &v=C[j];
            for(int r=0;r<11;r++){
                int a=others[j*11+r];
                if(find(v.begin(),v.end(),a)==v.end())v.push_back(a);
            }
            sort(v.begin(),v.end(),[&](int a,int z){return S[a*M+j]>S[z*M+j];});
        }
    }
    void insert(int item){
        int r=item/B,j=ids[item],a=item%B;
        auto &row=R[r],&col=C[j];
        int id=find(row.begin(),row.end(),a)-row.begin();
        int jd=find(col.begin(),col.end(),r)-col.begin();
        pair<double,double> choices[6];
        // Each query has a chain of 3 cutoffs. Only 7 possible order changes to consider.
        double cur=0.;int t=0;
        int ids2[11];int l=0;
        for(int z=0;l<10;z++)if(row[z]!=a)ids2[l++]=row[z];
        for(int k:{1,5,10}){
            int h=ids2[k-1];auto w=wr+r*B;auto q=Q+r*B*B;
            double no=utility(ids2,k,w,q,B,expo,type);ids2[k-1]=a;
            double yes=utility(ids2,k,w,q,B,expo,type);ids2[k-1]=h;
            choices[t++]={out[r*M+ids[r*B+h]],yes-no};
            int u=col[jd<k?k:k-1];double d=column*(wc[r*M+j]-wc[u*M+j]);
            choices[t++]={out[u*M+j],d};
            if(id<k)cur+=yes-no;
            if(jd<k)cur+=d;
        }
        sort(choices,choices+6);
        double lo=floor[r],hi=choices[0].first;
        double score=0,best=cur+1.e-5,where=-1.e10;
        for(int z=0;z<=6;z++){
            if(hi-lo>1.e-8&&score>best){where=(lo+hi)*.5;best=score;}
            if(z==6)break;
            score+=choices[z].second;lo=max(lo,hi);hi=(z<5)?choices[z+1].first:lo+.1;
        }
        if(where<-1.e9)return;
        out[r*M+j]=where;
        row.erase(row.begin()+id);col.erase(col.begin()+jd);
        auto i1=row.begin();while(i1!=row.end()&&out[r*M+ids[r*B+*i1]]>where)i1++;
        row.insert(i1,a);
        auto i2=col.begin();while(i2!=col.end()&&out[*i2*M+j]>where)i2++;
        col.insert(i2,r);
    }
};
extern "C" void order_search(const int *ids,const int* others,const float* wr,const float* wc,const float* q,double* S,int n,int m,int b,float ex,float c,int ty,int rounds){
    Order o(ids,others,wr,wc,q,S,n,m,b,ex,c,ty);
    mt19937 rnd(32851);
    for(int r=0;r<rounds;r++){
        shuffle(o.items.begin(),o.items.end(),rnd);
        for(int i:o.items)o.insert(i);
    }
}
