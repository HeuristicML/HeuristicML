// Discrete greedy fusion of two utility matrices under simultaneous top-set constraints.
// Build a permutation one choice at a time. Recompute the best possible remaining
// top-k utility for each vertex as if the two directions could be optimized
// independently. Its one-step loss is the key to the priority queue.
#include <queue>
#include <cmath>
#include <vector>
#include <algorithm>
using namespace std;

namespace {
struct Edge {
    int r,c;
    double a,b;
    long idx;
    bool done=false;
    int stamp=0;
};
struct Vertex {
    vector<int> all,sorted;
    int degree=0;
    double boundary[3]={0};
    double gap(double v) const {
        return max(0.,boundary[0]-v)+max(0.,boundary[1]-v)+max(0.,boundary[2]-v);
    }
};
struct Item {
    int id,stamp;
    double loss;
    double tie;
    bool operator < (const Item& b)const {
        if(loss!=b.loss)return loss>b.loss;
        if(tie!=b.tie)return tie<b.tie;
        return id>b.id;
    }
};
}
extern "C" int ranking(int n,int m,int count,const int* rows,const int* cols,const double* ra,const double* cb,
        float* out,double gamma){
    vector<Edge> e(count);
    vector<Vertex> v(n+m);
    for(int i=0;i<count;i++){
        int a=rows[i],b=cols[i];
        long idx=(long)a*m+b;
        e[i]=Edge{a,n+b,ra[i],cb[i]*gamma,idx};
        v[a].all.push_back(i);v[n+b].all.push_back(i);
    }
    vector<Item> backing;backing.reserve(count*4);
    priority_queue<Item> queue(less<Item>(),move(backing));
    auto update=[&](int i){
        auto& edge=e[i];
        if(edge.done)return;
        ++edge.stamp;
        if(v[edge.r].degree>=10 && v[edge.c].degree>=10)return;
        double x=v[edge.r].gap(edge.a),y=v[edge.c].gap(edge.b);
        if(!((x==0 && v[edge.r].degree<10)||(y==0 && v[edge.c].degree<10)))return;
        double s=x+y;
        queue.push(Item{i,edge.stamp,s,edge.a+edge.b});
    };
    auto refresh=[&](int a,bool advance){
        auto& node=v[a];
        if(advance){if(node.degree>=10)return;++node.degree;}
        double b[3]={};
        if(node.degree<10){
            int j=node.degree;
            for(auto id:node.sorted){
                if(e[id].done)continue;
                j++;
                if(j==1||j==5||j==10)b[j==1?0:j==5?1:2]=a<n?e[id].a:e[id].b;
                if(j==10)break;
            }
        }
        bool changed=false;
        for(int j=0;j<3;j++){
            if(b[j]!=node.boundary[j])changed=true;
            node.boundary[j]=b[j];
        }
        if(advance&&changed)for(int z:node.all)update(z);
    };
    for(int a=0;a<n+m;a++){
        auto& node=v[a];node.sorted=node.all;
        sort(node.sorted.begin(),node.sorted.end(),[&](int x,int y){return a<n?e[x].a>e[y].a:e[x].b>e[y].b;});
        refresh(a,false);
    }
    for(int i=0;i<count;i++)update(i);
    int placed=0;
    while(!queue.empty()){
        auto item=queue.top();queue.pop();
        auto& edge=e[item.id];
        if(edge.done||edge.stamp!=item.stamp)continue;
        if(v[edge.r].degree>=10&&v[edge.c].degree>=10)continue;
        edge.done=true;
        out[edge.idx]=2.f*count-placed;
        ++placed;
        refresh(edge.r,true);refresh(edge.c,true);
    }
    return placed;
}
