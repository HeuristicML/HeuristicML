#include <cmath>
#include <algorithm>
#include <vector>
#include <random>
#include <utility>
using namespace std;
// Discrete reinsertion search on the permutation of query thresholds. Order[u]<order[v] preferred.
extern "C" void choose_order(long N,long M,const int* u,const int* v,const double* cost,int* order,int rounds){
    vector<vector<pair<int,double>>> e(N);
    vector<int> items(N),perm(N),loc(N);
    for(int t=0;t<M;t++){
        e[u[t]].push_back({v[t],cost[t]});
        e[v[t]].push_back({u[t],-cost[t]});
    }
    for(int i=0;i<N;i++){perm[order[i]]=i;items[i]=i;}
    loc=perm;mt19937 rnd(34950);
    vector<pair<int,double>> weights;
    for(int r=0;r<rounds;r++){
        shuffle(items.begin(),items.end(),rnd);
        for(int node:items){
            int q=order[node];double cur=0.,a=0.;
            weights.clear();
            for(auto z:e[node]){
                if(order[z.first]<q)cur+=z.second;
                weights.push_back({order[z.first],z.second});
            }
            sort(weights.begin(),weights.end());
            // best insertion at one of the incident order boundaries
            int where=q,prev=0;
            double best=cur;
            for(int j=0;j<=int(weights.size());j++){
                int hi=(j<int(weights.size()))?weights[j].first:N;
                if(prev<=hi){
                    int desired=min(hi,max(prev,q));
                    if(a<best-1.e-7||(fabs(a-best)<1.e-7&&abs(desired-q)<abs(where-q))){where=desired;best=a;}
                }
                if(j<int(weights.size())){prev=hi+1;a+=weights[j].second;}
            }
            if(where>q)where--;
            if(where<q)for(int j=q;j>where;j--){order[perm[j-1]]=j;perm[j]=perm[j-1];}
            else for(int j=q;j<where;j++){order[perm[j+1]]=j;perm[j]=perm[j+1];}
            order[node]=where;perm[where]=node;
        }
    }
}
