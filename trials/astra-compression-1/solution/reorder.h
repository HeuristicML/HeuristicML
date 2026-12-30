#pragma once
#include "common.h"
#include <numeric>
// The order of documents is part of the code. Feed documents with
// overlapping language to the adaptive models consecutively.
struct Reorder {
    vector<int> perm;
    struct Term {u32 h,doc;bool operator<(Term x)const{return h==x.h?doc<x.doc:h<x.h;}};
    struct Point {int index;float w;};
    struct Link {float sim; int i,j;bool operator<(Link x)const{
        if(sim!=x.sim)return sim>x.sim;
        return i==x.i?j<x.j:i<x.i;
    }};
    // Inverted lists with tf/idf-type weighting. Find candidate
    // neighbors by overlap. No requirement to recompute the scores
    // at the receiving end.
    vector<Link> links(const Bytes&s,const vector<int>&bounds){
        int n=int(bounds.size())-1;
        vector<Term> all;
        all.reserve(s.size()/4);
        for(int i=0;i<n;i++){
            auto emit=[&](u64 h,u32 flag){all.push_back({(u32(mix(h))&0x7fffffff)|flag,u32(i)});};
            int b=bounds[i],e=bounds[i+1];
            u64 p=0,w=0;
            for(int j=b;j<=e;j++){
                int x=j<e?s[j]:0;
                int l=x|32;
                if((l>='a'&&l<='z')||x>127)w=w*359+l;
                else if(w){
                    if(w>255)emit(w,0);
                    if(p)emit(join(p,w),0x80000000u);
                    p=w;w=0;
                }
            }
        }
        sort(all.begin(),all.end());
        vector<vector<Point>> docs(n);
        vector<int> offset{0};vector<Point> post;
        vector<float> norm(n,0);
        for(int a=0,b,m=int(all.size());a<m;a=b){
            b=a+1;while(b<m&&all[b].h==all[a].h)b++;
            if(b-a<=1||all[b-1].doc==all[a].doc)continue;
            int df=0;
            for(int j=a;j<b;j++)df+=j==a||all[j-1].doc!=all[j].doc;
            if(df>min(512,1+n/3))continue;
            float scale=sqrtf(logf(float(2*n)/df))*(all[a].h>>31?.9f:1.f);
            int key=int(offset.size())-1;
            for(int j=a,k;j<b;j=k){
                int d=all[j].doc;
                k=j+1;while(k<b&&all[k].doc==all[j].doc)k++;
                float tf=scale*(1.f+.5f*logf(k-j));
                norm[d]+=tf*tf;
                post.push_back({d,tf});docs[d].push_back({key,tf});
            }
            offset.push_back(post.size());
        }
        vector<Term>().swap(all);
        for(float&v:norm)v=1.f/sqrtf(v+1.f);
        vector<Link> links;
        vector<float> scr(n);
        vector<int> found;vector<Link> tmp;
        for(int i=0;i<n;i++){
            found.clear();
            for(auto a:docs[i]){
                for(int k=offset[a.index],e=offset[a.index+1];k<e;k++){
                    auto v=post[k];
                    float &w=scr[v.index];
                    if(!w)found.push_back(v.index);
                    w+=v.w*a.w;
                }
            }
            tmp.clear();
            for(auto j:found){
                float score=scr[j]*norm[i]*norm[j];
                if(i!=j)tmp.push_back({score,i,j});
                scr[j]=0;
            }
            if(tmp.size()>24){nth_element(tmp.begin(),tmp.begin()+24,tmp.end());tmp.resize(24);}
            links.insert(links.end(),tmp.begin(),tmp.end());
        }
        return links;
    }
    void sortpages(const Bytes&s,const vector<int>&bounds){
        int n=int(bounds.size())-1;
        if(n<12||n>60000)return;
        vector<Link> v=links(s,bounds);
        sort(v.begin(),v.end());
        // Chain by strongest overlap without cycles or branching.
        vector<int> left(n,-1),right(n,-1),end(n);
        iota(end.begin(),end.end(),0);
        for(auto edge:v){
            int i=edge.i,j=edge.j;
            if(left[i]>=0||left[j]>=0||end[i]==j)continue;
            int a=end[i],b=end[j];end[a]=b;end[b]=a;
            if(right[i]<0)right[i]=j;else left[i]=j;
            if(right[j]<0)right[j]=i;else left[j]=i;
        }
        vector<int> starts;
        for(int j=0;j<n;j++)if(left[j]<0&&end[j]>=j)starts.push_back(j);
        auto len=[&](int i){return bounds[i+1]-bounds[i];};
        sort(starts.begin(),starts.end(),[&](int i,int j){return len(i)>len(j);});
        for(int j:starts){
            int prev=-1;
            while(j>=0){
                perm.push_back(j);
                int t=right[j]==prev?left[j]:right[j];
                prev=j;j=t;
            }
        }
        assert(int(perm.size())==n);
    }
    void io(Coder &c){
        // Uniform truncated binary on choices among remaining rows.
        int n=perm.size(),m=0;
        for(int k=15;k>=0;k--)m=2*m+c.bit(n>>k&1,.5f);
        n=m;perm.resize(m);
        vector<int> v(n),pos(n);iota(v.begin(),v.end(),0);pos=v;
        for(int i=0;i<n;i++,m--){
            int k=ilog(m),cut=(2<<k)-m;
            int x=pos[perm[i]],w=x<cut?x:(x+cut)/2,r=0;
            for(int j=k-1;j>=0;j--)r=2*r+c.bit(w>>j&1,.5f);
            if(r>=cut)r=2*r+c.bit((x+cut)&1,.5f)-cut;
            perm[i]=v[r];pos[v[m-1]]=r;v[r]=v[m-1];
        }
    }
};
