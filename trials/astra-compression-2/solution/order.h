#pragma once
#include "lexicon.h"
#include <numeric>

// Organize top-level records to make neighboring records more predictive.
// Record boundaries are a locally recognizable, non-self-overlapping marker.
struct Organize {
    static vector<int> starts(const Bytes& b){
        vector<int> t;
        for(int i=0;i+4<(int)b.size();++i)
            if(b[i]=='\n'&&b[i+1]==' '&&b[i+2]==' '&&b[i+3]=='<'&&alpha(b[i+4]))t.push_back(i);
        t.push_back(b.size());return t;
    }
    static void rearrange(Bytes& b,const vector<int>& pi){
        auto t=starts(b);check(t.size()==pi.size()+1);
        Bytes out;out.reserve(b.size());out.insert(out.end(),b.begin(),b.begin()+t[0]);
        for(int i:pi)out.insert(out.end(),b.begin()+t[i],b.begin()+t[i+1]);
        b.swap(out);
    }
    struct Item{int i;float w;};
    struct Term {
        vector<Item> list;
    };
    vector<int> permutation(const Bytes& b){
        vector<int> cuts=starts(b);
        int n=cuts.size()-1;
        if(n<2||n>=50000)return {};
        vector<int> pi;pi.reserve(n);
        vector<vector<Item>> docs(n);
        vector<Term> terms;
        unordered_map<u64,int> dict;
        vector<int> length(n);
        for(int j=0;j<n;++j){
            int from=cuts[j],to=cuts[j+1];
            length[j]=to-from;
            auto add=[&](u64 h,float inc){
                int x=dict.emplace(h,(int)terms.size()).first->second;
                if(x==(int)terms.size())terms.emplace_back();
                auto &t=terms[x];
                if(t.list.empty()||t.list.back().i!=j)t.list.push_back({j,inc});
                else t.list.back().w+=inc;
            };
            for(int i=from;i<to;){
                int k=i;u64 h=0;
                if(!alpha(b[i])&&b[i]<128){++i;continue;}
                while(i<to&&(alpha(b[i])||b[i]>=128))h=h*257+small(b[i++]);
                if(i-k<2)continue;
                add(h,(k-from<60)?4:1);
            }
        }
        dict.clear();
        for(int i=0;i<(int)terms.size();++i){
            auto &u=terms[i].list;int df=u.size();
            if(df==1||df>min(max(n/5,12),1500)){u.clear();continue;}
            float idf=logf(1+(float)n/df);
            idf=sqrtf(idf);
            for(auto& e:u){
                e.w=log1pf(e.w)*idf;
                docs[e.i].push_back({i,e.w});
            }
        }
        vector<float> norm(n),score(n);
        for(int i=0;i<n;++i){
            float s=1.f;for(auto &e:docs[i])s+=e.w*e.w;
            norm[i]=sqrtf(1/s);
        }
        vector<u8> seen(n);
        int best=int(max_element(length.begin(),length.end())-length.begin());
        for(int k=0;k<n;++k){
            int j=best;seen[j]=1;pi.push_back(j);
            for(float& w:score)w*=.65f;
            for(auto& t:docs[j])for(auto& e:terms[t.i].list)score[e.i]+=e.w*(t.w*norm[j]);
            float high=-1;best=-1;
            for(int i=0;i<n;++i)if(!seen[i]){
                float w=score[i]*norm[i];
                if(w>high){high=w;best=i;}
            }
        }
        return pi;
    }
    vector<int> decodeOrder;
    void order(Coder& coder,Bytes& b){
        vector<int> pi;
        if(!coder.dec)pi=permutation(b);
        int n=coder.field(pi.size(),16);
        if(!n)return;
        Permutation remaining(n);
        if(coder.dec)decodeOrder.resize(n);
        for(int i=0;i<n;++i){
            if(!coder.dec)remaining.next(coder,pi[i]);
            else decodeOrder.at(remaining.next(coder,0))=i;
        }
        if(!coder.dec)rearrange(b,pi);
        fprintf(stderr,"ordered %d records in %.2fs\n",n,timer());
    }
    void restore(Bytes& b){if(!decodeOrder.empty())rearrange(b,decodeOrder);}
};
