#include "common.h"
#include <chrono>
using namespace std;
static inline double now_sec(){ using namespace std::chrono; return duration<double>(steady_clock::now().time_since_epoch()).count(); }

struct Discount {
    double d1=0.5, d2=1.0, d3=1.5;
    inline double get(uint32_t c) const {
        if(c<=0) return 0.0;
        if(c==1) return d1;
        if(c==2) return d2;
        return d3;
    }
};

template <class T>
static inline void write_vec(FILE* f, const vector<T>& v){ if(!v.empty()) fwrite(v.data(), sizeof(T), v.size(), f); }

int main(int argc, char** argv){
    if(argc<3){ fprintf(stderr,"usage: lm_train tgt.ids out.lm [max_order]\n"); return 1; }
    string inp=argv[1], outp=argv[2];
    int MAXN = argc>3? atoi(argv[3]) : 5;
    int DMODE = argc>4? atoi(argv[4]) : 0;
    if(MAXN<2||MAXN>7){fprintf(stderr,"bad max order\n");return 1;}
    int PAD = MAXN-1;
    double t0=now_sec();
    IdData tgt=load_ids(inp.c_str());
    uint32_t N=tgt.N;
    uint32_t Vt=0; for(auto x: tgt.tok) if(x+1>Vt) Vt=x+1;
    uint32_t S_ID=Vt, E_ID=Vt+1, NUM_TOK=Vt+2;
    fprintf(stderr,"[lm] N=%u tokens=%zu Vt=%u t=%.2f\n",N,tgt.tok.size(),Vt,now_sec()-t0);

    vector<uint32_t> parent, token, rawcnt;
    vector<uint8_t> depth;
    vector<vector<uint32_t>> by_depth(MAXN+1);
    parent.reserve(8000000); token.reserve(8000000); rawcnt.reserve(8000000); depth.reserve(8000000);
    // root
    parent.push_back(0); token.push_back(0); rawcnt.push_back(0); depth.push_back(0);

    FlatMap<uint32_t> cmap; cmap.reserve(9000000, 0.68);
    vector<uint32_t> seq;
    seq.reserve(256);
    for(uint32_t s=0;s<N;s++){
        uint32_t m=tgt.off[s+1]-tgt.off[s];
        seq.clear();
        for(int k=0;k<PAD;k++) seq.push_back(S_ID);
        for(uint32_t k=0;k<m;k++) seq.push_back(tgt.tok[tgt.off[s]+k]);
        seq.push_back(E_ID);
        int L=(int)seq.size();
        for(int st=0; st<L; st++){
            uint32_t node=0;
            int maxlen=min(MAXN, L-st);
            for(int len=1; len<=maxlen; len++){
                int t=st+len-1;
                uint32_t tok=seq[t];
                uint64_t key=((uint64_t)node<<32)|tok;
                bool ins;
                uint32_t ch=cmap.get_or_insert(key, (uint32_t)parent.size(), ins);
                if(ins){
                    parent.push_back(node); token.push_back(tok); rawcnt.push_back(0); depth.push_back((uint8_t)(depth[node]+1));
                    uint32_t ni=(uint32_t)parent.size()-1;
                    by_depth[depth[ni]].push_back(ni);
                }
                node=ch;
                if(t>=PAD) rawcnt[node]++;
            }
        }
        if((s&32767)==0 && s>0) fprintf(stderr,"[lm] scan s=%u nodes=%zu t=%.2f\n",s,parent.size(),now_sec()-t0);
    }
    uint32_t num_nodes=parent.size();
    fprintf(stderr,"[lm] trie nodes=%u t=%.2f\n",num_nodes,now_sec()-t0);
    // free cmap
    cmap.keys.clear(); cmap.keys.shrink_to_fit(); cmap.vals.clear(); cmap.vals.shrink_to_fit();

    // CSR children
    vector<uint32_t> child_start(num_nodes+1,0);
    for(uint32_t v=1;v<num_nodes;v++) child_start[parent[v]+1]++;
    for(uint32_t i=0;i<num_nodes;i++) child_start[i+1]+=child_start[i];
    vector<uint32_t> arc_token(num_nodes-1), arc_child(num_nodes-1);
    vector<uint32_t> cur=child_start;
    for(uint32_t v=1;v<num_nodes;v++){
        uint32_t p=parent[v];
        uint32_t pos=cur[p]++;
        arc_token[pos]=token[v];
        arc_child[pos]=v;
    }
    vector<uint32_t>().swap(cur);
    // sort non-root child ranges by token
    for(uint32_t p=1;p<num_nodes;p++){
        uint32_t a=child_start[p], b=child_start[p+1];
        uint32_t n=b-a;
        if(n<=1) continue;
        if(n<=16){
            for(uint32_t i=a+1;i<b;i++){
                uint32_t tk=arc_token[i], ch=arc_child[i];
                uint32_t j=i;
                while(j>a && arc_token[j-1]>tk){ arc_token[j]=arc_token[j-1]; arc_child[j]=arc_child[j-1]; j--; }
                arc_token[j]=tk; arc_child[j]=ch;
            }
        } else {
            vector<pair<uint32_t,uint32_t>> tmp(n);
            for(uint32_t i=0;i<n;i++) tmp[i]={arc_token[a+i], arc_child[a+i]};
            sort(tmp.begin(), tmp.end());
            for(uint32_t i=0;i<n;i++){ arc_token[a+i]=tmp[i].first; arc_child[a+i]=tmp[i].second; }
        }
    }
    // root child direct array (before/after sort doesn't matter)
    vector<uint32_t> root_child(NUM_TOK, 0);
    for(uint32_t k=child_start[0]; k<child_start[1]; k++){
        root_child[arc_token[k]] = arc_child[k];
    }
    fprintf(stderr,"[lm] CSR built arcs=%zu t=%.2f\n",arc_child.size(),now_sec()-t0);

    auto find_child=[&](uint32_t p, uint32_t tok)->uint32_t{
        if(p==0){
            return tok<NUM_TOK ? root_child[tok] : 0;
        }
        uint32_t a=child_start[p], b=child_start[p+1];
        while(a<b){
            uint32_t mid=(a+b)>>1;
            uint32_t tk=arc_token[mid];
            if(tk==tok) return arc_child[mid];
            if(tk<tok) a=mid+1; else b=mid;
        }
        return 0;
    };
    // suffix links
    vector<uint32_t> suffix(num_nodes,0);
    for(uint32_t v=1; v<num_nodes; v++){
        if(depth[v]==1){ suffix[v]=0; }
        else {
            uint32_t p=suffix[parent[v]];
            uint32_t ch=find_child(p, token[v]);
            if(ch==0){
                // walk back if needed
                p=parent[v];
                while(p!=0){ p=suffix[p]; ch=find_child(p, token[v]); if(ch) break; }
            }
            suffix[v]=ch;
        }
    }
    fprintf(stderr,"[lm] suffix built t=%.2f\n",now_sec()-t0);

    // modified counts: zero depths 1..4, then add for nodes depth 2..5 to suffix
    for(uint32_t v=1; v<num_nodes; v++) if(depth[v]<=MAXN-1) rawcnt[v]=0;
    for(uint32_t v=1; v<num_nodes; v++){
        if(depth[v]>=2 && depth[v]<=MAXN){
            uint32_t sf=suffix[v];
            if(sf!=0) rawcnt[sf]++;
        }
    }
    // compute discounts per order from m counts
    vector<Discount> discounts(6);
    for(int k=2;k<=MAXN;k++){
        uint64_t n1=0,n2=0,n3=0,n4=0, ntot=0;
        for(uint32_t v: by_depth[k]){
            uint32_t c=rawcnt[v];
            if(c==0) continue;
            ntot++;
            if(c==1) n1++; else if(c==2) n2++; else if(c==3) n3++; else if(c==4) n4++;
        }
        double Y = (n1+2*n2>0) ? (double)n1/(double)(n1+2*n2) : 0.5;
        double d1 = n1>0 ? 1.0 - 2.0*Y*(double)n2/(double)n1 : 0.5;
        double d2 = n2>0 ? 2.0 - 3.0*Y*(double)n3/(double)n2 : 1.0;
        double d3 = n3>0 ? 3.0 - 4.0*Y*(double)n4/(double)n3 : 1.5;
        if(d1<0) d1=0; if(d1>1) d1=1;
        if(d2<0) d2=0; if(d2>2) d2=2;
        if(d3<0) d3=0; if(d3>3) d3=3;
        if(DMODE==1){ d1=0.75; d2=0.75; d3=0.75; }
        else if(DMODE==2){ d1=0.7; d2=1.0; d3=1.3; }
        else if(DMODE==3){ d1=0.8; d2=1.2; d3=1.5; }
        discounts[k] = Discount{d1,d2,d3};
        fprintf(stderr,"[lm] order %d: nodes=%llu n1=%llu n2=%llu n3=%llu n4=%llu D=(%.3f,%.3f,%.3f)\n",k,(unsigned long long)ntot,(unsigned long long)n1,(unsigned long long)n2,(unsigned long long)n3,(unsigned long long)n4,d1,d2,d3);
    }
    // totals and disc sums
    vector<double> total(num_nodes,0.0), disc(num_nodes,0.0);
    for(uint32_t v=1; v<num_nodes; v++){
        uint32_t p=parent[v];
        double c=(double)rawcnt[v];
        total[p] += c;
        if(depth[v]>=2){
            disc[p] += discounts[depth[v]].get(rawcnt[v]);
        }
    }
    double total_root = total[0];
    // probabilities
    vector<double> prob(num_nodes,0.0);
    vector<float> logprob(num_nodes, -1e30f);
    for(uint32_t v: by_depth[1]){
        double c=(double)rawcnt[v];
        double p = (total_root>0)? c/total_root : 0.0;
        prob[v]=p;
        if(p>0) logprob[v]=(float)log(p);
    }
    for(int k=2;k<=MAXN;k++){
        for(uint32_t v: by_depth[k]){
            uint32_t p=parent[v];
            double tp=total[p];
            if(tp<=0){ prob[v]=0; logprob[v]=-1e30f; continue; }
            double c=(double)rawcnt[v];
            double D=discounts[k].get(rawcnt[v]);
            double num = (c>D)? (c-D)/tp : 0.0;
            double lam = disc[p]/tp;
            double lower = prob[suffix[v]];
            double pv = num + lam*lower;
            if(pv<0) pv=0;
            prob[v]=pv;
            logprob[v] = pv>0 ? (float)log(pv) : -1e30f;
        }
    }
    vector<float> logbackoff(num_nodes, 0.0f);
    for(uint32_t v=1; v<num_nodes; v++){
        if(total[v]>0){
            double lam = disc[v]/total[v];
            if(lam>0) logbackoff[v]=(float)log(lam);
            else logbackoff[v]=-1e30f;
        } else logbackoff[v]=0.0f;
    }
    // start state: 4 <s>
    uint32_t start_node=0;
    for(int i=0;i<PAD;i++){ start_node=find_child(start_node, S_ID); if(!start_node) break; }
    if(start_node==0) fprintf(stderr,"[lm] WARNING no start node for 4 <s>, using root\n");
    fprintf(stderr,"[lm] probs done total_root=%.1f start_node=%u t=%.2f\n",total_root,start_node,now_sec()-t0);
    // write binary
    FILE* f=open_w(outp.c_str());
    write_u32(f, Vt);
    write_u32(f, num_nodes);
    write_u32(f, (uint32_t)arc_child.size());
    write_u32(f, start_node);
    float log_unk = -18.0f;
    fwrite(&log_unk,4,1,f);
    uint32_t mo=(uint32_t)MAXN; fwrite(&mo,4,1,f);
    write_vec(f, child_start);
    write_vec(f, suffix);
    write_vec(f, depth);
    write_vec(f, logprob);
    write_vec(f, logbackoff);
    write_vec(f, arc_token);
    write_vec(f, arc_child);
    write_vec(f, root_child);
    fclose(f);
    fprintf(stderr,"[lm] wrote %s t=%.2f\n",outp.c_str(),now_sec()-t0);
    return 0;
}
