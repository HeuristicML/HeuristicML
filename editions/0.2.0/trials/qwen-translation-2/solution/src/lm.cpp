// Modified Kneser-Ney 5-gram LM, count-based (no gradient methods).
#include "common.h"
typedef unsigned __int128 u128;
static const int B=21;
static inline u128 maskn(int n){ return (((u128)1)<<(B*n))-1; }
struct Ent { u128 key; uint32_t cnt; };
static vector<Ent> uniq_count(vector<u128>& v){
    sort(v.begin(),v.end());
    vector<Ent> out; out.reserve(v.size()/2);
    size_t i=0; while(i<v.size()){ size_t j=i+1; while(j<v.size()&&v[j]==v[i]) j++; out.push_back({v[i],(uint32_t)(j-i)}); i=j;}
    return out;
}
int main(int argc,char**argv){
    if(argc<4){fprintf(stderr,"usage: lm out.bin vocab textfiles...\n");return 1;}
    string out=argv[1],vocabfn=argv[2];
    Vocab v; v.load(vocabfn);
    uint32_t UNK=v.words.size(), BOS=UNK+1, EOS=UNK+2;
    const int ORD=5;
    vector<vector<u128>> occ(ORD+1);
    for(int a=3;a<argc;a++){
        auto lines=read_lines(argv[a]);
        for(auto&line:lines){
            vector<uint32_t> ids(4,BOS);
            for(auto&w:split_ws(line)){ auto it=v.map.find(w); ids.push_back(it==v.map.end()?UNK:it->second);}
            ids.push_back(EOS);
            for(int n=1;n<=ORD;n++){
                u128 k=0; int L=ids.size();
                for(int p=0;p<L;p++){
                    k=((k<<B)|ids[p])&maskn(n);
                    if(p>=n-1) occ[n].push_back(k);
                }
            }
        }
    }
    fprintf(stderr,"lm: counted\n");
    vector<vector<Ent>> raw(ORD+1), cont(ORD+1);
    for(int n=1;n<=ORD;n++){ raw[n]=uniq_count(occ[n]); occ[n].clear(); occ[n].shrink_to_fit(); fprintf(stderr,"order %d unique %zu\n",n,raw[n].size()); }
    // continuation counts for orders 1..4 from raw[n+1]
    for(int n=1;n<ORD;n++){
        vector<u128> cv; cv.reserve(raw[n+1].size());
        for(auto&e:raw[n+1]){ u128 suffix=e.key&maskn(n); u128 left=e.key>>(B*n); cv.push_back((suffix<<B)|left); }
        sort(cv.begin(),cv.end());
        size_t i=0; while(i<cv.size()){ u128 suf=cv[i]>>B; size_t j=i; while(j<cv.size()&&(cv[j]>>B)==suf) j++; cont[n].push_back({suf,(uint32_t)(j-i)}); i=j;}
        fprintf(stderr,"cont order %d unique %zu\n",n,cont[n].size());
    }
    // discounts per order
    double D[ORD+1][3];
    for(int n=1;n<=ORD;n++){
        auto&src=(n==ORD)?raw[n]:cont[n];
        double n1=0,n2=0,n3=0,n4=0;
        for(auto&e:src){ if(e.cnt==1)n1++; else if(e.cnt==2)n2++; else if(e.cnt==3)n3++; else if(e.cnt==4)n4++; }
        double Y=n1/(n1+2*n2+1e-9);
        D[n][0]=1-2*Y*n2/(n1+1e-9); D[n][1]=2-3*Y*n3/(n2+1e-9); D[n][2]=3-4*Y*n4/(n3+1e-9);
        D[n][0]=min(max(D[n][0],0.05),0.99); D[n][1]=min(max(D[n][1],1.05),1.99); D[n][2]=min(max(D[n][2],2.05),2.99);
        fprintf(stderr,"order %d D=%.3f %.3f %.3f\n",n,D[n][0],D[n][1],D[n][2]);
    }
    auto disc=[&](int n,uint32_t c)->double{ return c==1?D[n][0]:(c==2?D[n][1]:D[n][2]); };
    // group by context to get denom, N1,N2,N3 ; produce probs for order n and bo for order n-1
    // tables[n]: map hash -> (logprob, logbo)
    vector<vector<pair<uint64_t,pair<float,float>>>> tabs(ORD+1);
    // bo values for contexts of order n-1 computed from distribution at order n
    vector<vector<pair<uint64_t,float>>> bos(ORD+1); // for n-gram contexts (order n-1 keys), from order n grouping
    for(int n=1;n<=ORD;n++){
        auto&src=(n==ORD)?raw[n]:cont[n];
        // src sorted by packed key; context = key>>B (for n==1 context=0)
        vector<float> probs(src.size());
        size_t i=0;
        while(i<src.size()){
            u128 ctx=(n==1)?0:(src[i].key>>B);
            size_t j=i; double denom=0; double N1=0,N2=0,N3=0;
            while(j<src.size() && ((n==1)?0:(src[j].key>>B))==ctx){ denom+=src[j].cnt; if(src[j].cnt==1)N1++; else if(src[j].cnt==2)N2++; else N3++; j++; }
            double bow=(D[n][0]*N1+D[n][1]*N2+D[n][2]*N3)/denom;
            if(n>1){ uint32_t ids[5]; u128 k=ctx; for(int t=n-2;t>=0;t--){ ids[t]=k&((1u<<B)-1); k>>=B;} bos[n-1].push_back({seq_hash(ids,n-1),(float)log(max(bow,1e-12))}); }
            for(size_t q=i;q<j;q++){ double p=(src[q].cnt-disc(n,src[q].cnt))/denom; probs[q]=(float)log(max(p,1e-12)); }
            i=j;
        }
        // build table entries for order n: prob from probs, bo from bos[n] (computed when processing order n+1) -> fill later
        tabs[n].resize(src.size());
        for(size_t q=0;q<src.size();q++){
            uint32_t ids[5]; u128 k=src[q].key; for(int t=n-1;t>=0;t--){ ids[t]=k&((1u<<B)-1); k>>=B;}
            tabs[n][q].first=seq_hash(ids,n); tabs[n][q].second.first=probs[q];
        }
    }
    // attach bo: bos[m] holds backoff weights for m-gram contexts (from order m+1). attach to tabs[m].
    for(int m=1;m<ORD;m++){
        sort(bos[m].begin(),bos[m].end());
        // tabs[m] keys unique; merge
        unordered_map<uint64_t,float> bm; bm.reserve(bos[m].size()*2);
        for(auto&p:bos[m]) bm[p.first]=p.second;
        for(auto&e:tabs[m]){ auto it=bm.find(e.first); e.second.second=(it==bm.end())?0.0f:it->second; }
    }
    for(auto&e:tabs[ORD]) e.second.second=0.0f;
    FILE* f=fopen(out.c_str(),"wb");
    uint32_t ord=ORD; fwrite(&ord,4,1,f);
    for(int n=1;n<=ORD;n++){ uint64_t sz=tabs[n].size(); fwrite(&sz,8,1,f);
        for(auto&e:tabs[n]){ fwrite(&e.first,8,1,f); fwrite(&e.second.first,4,1,f); fwrite(&e.second.second,4,1,f);} }
    fclose(f);
    fprintf(stderr,"lm done\n");
    return 0;
}
