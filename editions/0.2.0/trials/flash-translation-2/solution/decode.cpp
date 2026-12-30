#include "common.h"
#include <chrono>
#include <thread>
#include <atomic>
#include <unordered_map>
#include <fstream>
#include <sstream>
using namespace std;
static inline double now_sec(){ using namespace std::chrono; return duration<double>(steady_clock::now().time_since_epoch()).count(); }
using u128 = unsigned __int128;
static constexpr uint32_t INVALID_TOK = 0xFFFFFFFFu;
static constexpr uint32_t COPY_TAG = 0x80000000u;

struct LMTable {
    uint32_t Vt=0, num_nodes=0, num_arcs=0, start_node=0;
    uint32_t num_tokens=0;
    uint32_t max_order=5;
    float log_unk=-18.0f;
    vector<uint32_t> child_start, suffix, arc_token, arc_child, root_child;
    vector<uint8_t> depth;
    vector<float> logprob, logbackoff;
    vector<float> unigram_logp;
    void load(const char* path){
        FILE* f=open_r(path);
        Vt=read_u32(f);
        num_nodes=read_u32(f);
        num_arcs=read_u32(f);
        start_node=read_u32(f);
        if(fread(&log_unk,4,1,f)!=1) exit(1);
        max_order=read_u32(f);
        num_tokens=Vt+2;
        child_start.resize(num_nodes+1);
        if(fread(child_start.data(),4,num_nodes+1,f)!=num_nodes+1) exit(1);
        suffix.resize(num_nodes);
        if(fread(suffix.data(),4,num_nodes,f)!=num_nodes) exit(1);
        depth.resize(num_nodes);
        if(fread(depth.data(),1,num_nodes,f)!=num_nodes) exit(1);
        logprob.resize(num_nodes);
        if(fread(logprob.data(),4,num_nodes,f)!=num_nodes) exit(1);
        logbackoff.resize(num_nodes);
        if(fread(logbackoff.data(),4,num_nodes,f)!=num_nodes) exit(1);
        arc_token.resize(num_arcs);
        if(fread(arc_token.data(),4,num_arcs,f)!=num_arcs) exit(1);
        arc_child.resize(num_arcs);
        if(fread(arc_child.data(),4,num_arcs,f)!=num_arcs) exit(1);
        root_child.resize(num_tokens);
        if(fread(root_child.data(),4,num_tokens,f)!=num_tokens) exit(1);
        fclose(f);
        unigram_logp.resize(Vt);
        for(uint32_t w=0;w<Vt;w++){
            uint32_t nd=root_child[w];
            unigram_logp[w] = nd? logprob[nd] : log_unk;
        }
    }
    inline uint32_t find_child(uint32_t p, uint32_t tok) const {
        if(p==0){
            return (tok < root_child.size()) ? root_child[tok] : 0;
        }
        uint32_t a=child_start[p], b=child_start[p+1];
        if(a==b) return 0;
        if(b-a==1){
            return (arc_token[a]==tok) ? arc_child[a] : 0;
        }
        while(a<b){
            uint32_t mid=(a+b)>>1;
            uint32_t tk=arc_token[mid];
            if(tk==tok) return arc_child[mid];
            if(tk<tok) a=mid+1; else b=mid;
        }
        return 0;
    }
    inline float score(uint32_t ctx, uint32_t tok, uint32_t &next_ctx) const {
        float acc=0.0f;
        uint32_t cur=ctx;
        while(true){
            uint32_t ch=find_child(cur, tok);
            if(ch){
                next_ctx = (depth[ch]>=max_order) ? suffix[ch] : ch;
                return acc + logprob[ch];
            }
            if(cur==0){
                next_ctx = 0;
                return acc + log_unk;
            }
            acc += logbackoff[cur];
            cur = suffix[cur];
        }
    }
};

struct PTEntry {
    uint64_t hash;
    uint32_t start;
    uint32_t count;
};
struct PTOpt {
    uint32_t tgt_off;
    uint16_t tgt_len;
    uint16_t pad;
    float lp_ef, lp_fe, lex_ef, lex_fe;
    float log_count;
    float f0, f1, f2, f3, f4, f5;
};
struct PhraseTable {
    uint32_t max_f=0, max_e=0, num_src=0, num_opts=0, num_tok=0;
    vector<PTEntry> srcs;
    vector<PTOpt> opts;
    vector<uint32_t> tgt_pool;
    void load(const char* path){
        FILE* f=open_r(path);
        max_f=read_u32(f); max_e=read_u32(f); num_src=read_u32(f); num_opts=read_u32(f); num_tok=read_u32(f);
        srcs.resize(num_src);
        if(fread(srcs.data(), sizeof(PTEntry), num_src, f)!=num_src) exit(1);
        opts.resize(num_opts);
        if(fread(opts.data(), sizeof(PTOpt), num_opts, f)!=num_opts) exit(1);
        tgt_pool.resize(num_tok);
        if(fread(tgt_pool.data(),4,num_tok,f)!=num_tok) exit(1);
        fclose(f);
    }
    inline bool lookup(uint64_t hash, uint32_t &start, uint32_t &count) const {
        uint32_t a=0, b=num_src;
        while(a<b){
            uint32_t mid=(a+b)>>1;
            uint64_t h=srcs[mid].hash;
            if(h==hash){ start=srcs[mid].start; count=srcs[mid].count; return true; }
            if(h<hash) a=mid+1; else b=mid;
        }
        return false;
    }
};

struct LexTable {
    uint32_t nsrc=0, ntgt=0, K=0;
    vector<uint32_t> row_start;
    vector<uint32_t> ids;
    vector<float> probs;
    void load(const char* path){
        FILE* f=open_r(path);
        nsrc=read_u32(f); ntgt=read_u32(f); K=read_u32(f);
        row_start.resize(nsrc+1);
        vector<pair<uint32_t,float>> tmp;
        row_start[0]=0;
        for(uint32_t s=0;s<nsrc;s++){
            uint16_t n; if(fread(&n,2,1,f)!=1) exit(1);
            tmp.resize(n);
            for(uint16_t k=0;k<n;k++){ tmp[k].first=read_u32(f); tmp[k].second=read_f32(f); }
            sort(tmp.begin(), tmp.end(), [](const auto&a,const auto&b){return a.first<b.first;});
            for(auto &pr: tmp){ ids.push_back(pr.first); probs.push_back(pr.second); }
            row_start[s+1]=ids.size();
        }
        // skip null probs
        fclose(f);
    }
    inline void top_k(uint32_t src, int k, vector<pair<float,uint32_t>>& out) const {
        out.clear();
        uint32_t a=row_start[src], b=row_start[src+1];
        for(uint32_t idx=a; idx<b; idx++){
            float p=probs[idx];
            if(out.size()< (size_t)k){ out.push_back({p, ids[idx]}); sort(out.begin(),out.end(),[](const auto&x,const auto&y){return x.first>y.first;}); }
            else if(p>out.back().first){ out.back()={p,ids[idx]}; sort(out.begin(),out.end(),[](const auto&x,const auto&y){return x.first>y.first;}); }
        }
    }
};

struct Weights {
    float lpef=0.2f, lpfe=0.2f, lexef=0.2f, lexfe=0.2f;
    float phrase=-0.05f;
    float wp=0.0f;
    float dist=-0.1f;
    float copy=-5.0f;
    float fc=1.0f;
    float count=0.0f;
    float f0=0.0f, f1=0.0f, f2=0.0f, f3=0.0f;
    float lmw=1.0f;
    float oov_alt=-1000.0f;
};

struct SrcOpt {
    u128 mask;
    uint32_t emit_off;
    uint16_t emit_len;
    uint8_t cover_len;
    uint8_t kind;
    float static_score;
};
struct Hyp {
    u128 cov;
    uint32_t lm_state;
    uint32_t emit_off;
    uint16_t emit_len;
    int16_t last_end;
    int16_t last_start;
    uint8_t kind;
    uint8_t pad;
    uint64_t parent;
    float score;
    float rank;
};

struct Worker {
    const LMTable &lm;
    const PhraseTable &pt;
    const LexTable &lex;
    const unordered_map<string,uint32_t> &src_map;
    const unordered_map<string,uint32_t> &tgt_map;
    const vector<string> &tgt_words;
    Weights W;
    int beam;
    int window;
    int max_f;
    // scratch
    vector<uint32_t> fid;
    vector<vector<SrcOpt>> pos_opts;
    vector<uint32_t> emit_pool;
    vector<float> fc_suffix;
    vector<vector<Hyp>> stacks;
    vector<uint32_t> out_toks;
    vector<pair<uint32_t,uint16_t>> ranges;
    vector<pair<float,uint32_t>> lex_top;

    Worker(const LMTable &lm_, const PhraseTable &pt_, const LexTable &lex_,
           const unordered_map<string,uint32_t> &sm, const unordered_map<string,uint32_t> &tm,
           const vector<string> &tw, Weights w, int b, int win)
        : lm(lm_), pt(pt_), lex(lex_), src_map(sm), tgt_map(tm), tgt_words(tw), W(w), beam(b), window(win) {
        max_f = pt.max_f;
        pos_opts.resize(256);
    }

    inline int first_uncovered(u128 cov, int n) const {
        uint64_t lo = (uint64_t)cov;
        uint64_t notlo = ~lo;
        if(notlo){
            int u=__builtin_ctzll(notlo);
            if(u<n) return u;
            return n;
        }
        if(n<=64) return n;
        uint64_t hi = (uint64_t)(cov >> 64);
        uint64_t nothi = ~hi;
        if(nothi){
            int u=64+__builtin_ctzll(nothi);
            return u<n?u:n;
        }
        return n;
    }

    void preprocess(const vector<string> &stoks){
        int n=(int)stoks.size();
        fid.resize(n);
        uint32_t Vs = (uint32_t)lex.nsrc;
        for(int i=0;i<n;i++){
            auto it=src_map.find(stoks[i]);
            fid[i] = (it!=src_map.end()) ? it->second : Vs;
        }
        // clear structures
        if((int)pos_opts.size() < n+1) pos_opts.resize(n+1);
        for(int i=0;i<n;i++) pos_opts[i].clear();
        emit_pool.clear();
        vector<uint32_t> hashbuf(max_f);
        for(int i=0;i<n;i++){
            bool has_len1=false;
            // phrase table options
            int maxl=min(max_f, n-i);
            for(int len=1; len<=maxl; len++){
                // compute hash incrementally? hash_phrase expects pointer; use fid directly
                uint64_t h=hash_phrase(&fid[i], len);
                uint32_t start,cnt;
                if(pt.lookup(h,start,cnt)){
                    for(uint32_t k=0;k<cnt;k++){
                        const PTOpt &o=pt.opts[start+k];
                        if(o.tgt_len==0) continue;
                        SrcOpt so;
                        so.cover_len=(uint8_t)len;
                        so.emit_off=(uint32_t)emit_pool.size();
                        so.emit_len=o.tgt_len;
                        so.kind=0;
                        so.mask = ((((u128)1)<<len)-1) << i;
                        so.static_score = W.lpef*o.lp_ef + W.lpfe*o.lp_fe + W.lexef*o.lex_ef + W.lexfe*o.lex_fe
                                          + W.phrase + W.wp*(float)o.tgt_len + W.count*o.log_count
                                          + W.f0*o.f0 + W.f1*o.f1 + W.f2*o.f2 + W.f3*o.f3;
                        emit_pool.insert(emit_pool.end(), pt.tgt_pool.begin()+o.tgt_off, pt.tgt_pool.begin()+o.tgt_off+o.tgt_len);
                        pos_opts[i].push_back(so);
                        if(len==1) has_len1=true;
                    }
                }
            }
            // copy option always
            {
                SrcOpt so;
                so.cover_len=1;
                so.emit_off=(uint32_t)emit_pool.size();
                so.emit_len=1;
                so.mask = ((u128)1)<<i;
                so.kind=1;
                so.static_score = W.copy + W.wp;
                auto it=tgt_map.find(stoks[i]);
                uint32_t tok = (it!=tgt_map.end()) ? it->second : (COPY_TAG | (uint32_t)i);
                emit_pool.push_back(tok);
                pos_opts[i].push_back(so);
            }
            // lexicon fallback if no length-1 phrase option
            if(!has_len1 && fid[i] < Vs){
                lex.top_k(fid[i], 2, lex_top);
                for(auto &pr: lex_top){
                    if(pr.first < 1e-6f) continue;
                    SrcOpt so;
                    so.cover_len=1;
                    so.emit_off=(uint32_t)emit_pool.size();
                    so.emit_len=1;
                    so.mask = ((u128)1)<<i;
                    so.kind=2;
                    float lp=logf(pr.first);
                    so.static_score = (W.lpef + W.lexef)*lp + W.phrase + W.wp;
                        emit_pool.push_back(pr.second);
                    pos_opts[i].push_back(so);
                }
            }
            // OOV alternatives: affix / compound-split based on known source words
            if(fid[i] >= Vs && W.oov_alt > -100.0f){
                const string &s = stoks[i];
                int L = (int)s.size();
                auto add_alt_single = [&](uint32_t srcid){
                    lex.top_k(srcid, 1, lex_top);
                    if(lex_top.empty() || lex_top[0].first < 1e-6f) return;
                    float lp = logf(lex_top[0].first);
                    SrcOpt so;
                    so.cover_len=1; so.emit_off=(uint32_t)emit_pool.size(); so.emit_len=1;
                    so.mask = ((u128)1)<<i; so.kind=2;
                    so.static_score = (W.lpef + W.lexef)*lp + W.phrase + W.wp + W.oov_alt;
                    emit_pool.push_back(lex_top[0].second);
                    pos_opts[i].push_back(so);
                };
                for(int k=L-1; k>=4; k--){
                    auto it=src_map.find(s.substr(0,k));
                    if(it!=src_map.end()){ add_alt_single(it->second); break; }
                }
                for(int k=1; k<=L-4; k++){
                    auto it=src_map.find(s.substr(k));
                    if(it!=src_map.end()){ add_alt_single(it->second); break; }
                }
                if(L>=6){
                    struct SplitCand { uint32_t t1,t2; float lp; };
                    SplitCand best[2]; int nb=0;
                    for(int k=3; k<=L-3; k++){
                        auto it1=src_map.find(s.substr(0,k));
                        if(it1==src_map.end()) continue;
                        auto it2=src_map.find(s.substr(k));
                        if(it2==src_map.end()) continue;
                        lex.top_k(it1->second, 1, lex_top);
                        if(lex_top.empty() || lex_top[0].first < 1e-6f) continue;
                        uint32_t t1=lex_top[0].second; float p1=lex_top[0].first;
                        lex.top_k(it2->second, 1, lex_top);
                        if(lex_top.empty() || lex_top[0].first < 1e-6f) continue;
                        uint32_t t2=lex_top[0].second; float p2=lex_top[0].first;
                        float lp = logf(p1*p2);
                        SplitCand sc{t1,t2,lp};
                        if(nb<2){ best[nb++]=sc; if(nb==2 && best[0].lp<best[1].lp) swap(best[0],best[1]); }
                        else if(sc.lp>best[1].lp){ best[1]=sc; if(best[0].lp<best[1].lp) swap(best[0],best[1]); }
                    }
                    for(int b=0;b<nb;b++){
                        SrcOpt so;
                        so.cover_len=1; so.emit_off=(uint32_t)emit_pool.size(); so.emit_len=2;
                        so.mask = ((u128)1)<<i; so.kind=2;
                        so.static_score = (W.lpef + W.lexef)*best[b].lp + W.phrase + 2.0f*W.wp + W.oov_alt;
                        emit_pool.push_back(best[b].t1); emit_pool.push_back(best[b].t2);
                        pos_opts[i].push_back(so);
                    }
                }
            }
        }
        // future cost DP
        fc_suffix.assign(n+1, 0.0f);
        for(int i=n-1;i>=0;i--){
            float best=-1e30f;
            for(const auto &so: pos_opts[i]){
                int j=i+so.cover_len;
                if(j>n) continue;
                float est=so.static_score;
                for(int k=0;k<so.emit_len;k++){
                    uint32_t w=emit_pool[so.emit_off+k];
                    est += W.lmw * ((w < lm.Vt) ? lm.unigram_logp[w] : lm.log_unk);
                }
                est += fc_suffix[j];
                if(est>best) best=est;
            }
            fc_suffix[i]=best;
        }
    }

    void prune_stack(vector<Hyp> &v){
        if((int)v.size() <= beam) return;
        nth_element(v.begin(), v.begin()+beam, v.end(), [](const Hyp&a,const Hyp&b){ return a.rank>b.rank; });
        v.resize(beam);
    }

    string translate_chunk(const vector<string> &stoks){
        int n=(int)stoks.size();
        if(n==0) return "the";
        preprocess(stoks);
        if((int)stacks.size() < n+1) stacks.resize(n+1);
        for(int c=0;c<=n;c++) stacks[c].clear();
        Hyp init;
        init.cov=0; init.lm_state=lm.start_node; init.emit_off=0; init.emit_len=0; init.last_end=-1; init.last_start=-1; init.pad=0; init.kind=0;
        init.parent=~0ULL; init.score=0.0f; init.rank=W.fc*fc_suffix[0];
        stacks[0].push_back(init);
        for(int c=0;c<n;c++){
            auto &st=stacks[c];
            if(st.empty()) continue;
            prune_stack(st);
            int sz=(int)st.size();
            for(int hi=0; hi<sz; hi++){
                const Hyp &h = st[hi];
                int u=first_uncovered(h.cov, n);
                int imax=min(n-1, u+window);
                for(int i=u; i<=imax; i++){
                    if(i<64){ if((((uint64_t)h.cov) >> i) & 1ULL) continue; }
                    else { if((((uint64_t)(h.cov>>64)) >> (i-64)) & 1ULL) continue; }
                    const auto &opts=pos_opts[i];
                    for(const auto &so: opts){
                        if((h.cov & so.mask) != 0) continue;
                        int nc=c+so.cover_len;
                        if(nc>n) continue;
                        u128 ncov = h.cov | so.mask;
                        uint32_t lstate = h.lm_state;
                        float lm_sc=0.0f;
                        for(int k=0;k<so.emit_len;k++){
                            uint32_t w=emit_pool[so.emit_off+k];
                            uint32_t lw = (w < lm.Vt) ? w : INVALID_TOK;
                            uint32_t nlstate;
                            lm_sc += W.lmw * lm.score(lstate, lw, nlstate);
                            lstate=nlstate;
                        }
                        int dist = (h.last_end < 0) ? i : abs(i - ((int)h.last_end + 1));
                        int endloc = i + so.cover_len - 1;
                        float sc = h.score + so.static_score + W.dist*(float)dist + lm_sc;
                        Hyp nh;
                        nh.cov=ncov;
                        nh.lm_state=lstate;
                        nh.emit_off=so.emit_off;
                        nh.emit_len=so.emit_len;
                        nh.last_end=(int16_t)endloc;
                        nh.last_start=(int16_t)i;
                        nh.pad=0;
                        nh.kind=so.kind;
                        nh.parent = ((uint64_t)(uint32_t)c << 32) | (uint32_t)hi;
                        nh.score=sc;
                        int nu = (nc==n)? n : first_uncovered(ncov, n);
                        nh.rank = sc + W.fc*fc_suffix[nu];
                        stacks[nc].push_back(nh);
                    }
                }
            }
        }
        // final
        auto &fin=stacks[n];
        if(fin.empty()) return fallback_copy(stoks);
        prune_stack(fin);
        float best=-1e30f; int besti=-1;
        for(int i=0;i<(int)fin.size();i++){
            uint32_t dummy;
            float sc=fin[i].score + W.lmw * lm.score(fin[i].lm_state, lm.Vt+1, dummy);
            if(sc>best){ best=sc; besti=i; }
        }
        if(besti<0) return fallback_copy(stoks);
        // reconstruct
        ranges.clear();
        int c=n; uint32_t idx=(uint32_t)besti;
        while(c>0){
            const Hyp &h=stacks[c][idx];
            ranges.push_back({h.emit_off, h.emit_len});
            uint64_t par=h.parent;
            c=(int)(par>>32); idx=(uint32_t)(par & 0xFFFFFFFFu);
        }
        out_toks.clear();
        for(int r=(int)ranges.size()-1; r>=0; r--){
            uint32_t off=ranges[r].first; uint16_t len=ranges[r].second;
            for(int k=0;k<len;k++) out_toks.push_back(emit_pool[off+k]);
        }
        if(out_toks.empty()) return fallback_copy(stoks);
        string res;
        res.reserve(out_toks.size()*8);
        for(size_t k=0;k<out_toks.size();k++){
            uint32_t w=out_toks[k];
            if(k) res.push_back(' ');
            if(w < lm.Vt){
                res += tgt_words[w];
            } else if(w & COPY_TAG){
                uint32_t si = w & 0x7FFFFFFFu;
                if(si < stoks.size()) res += stoks[si]; else res += "unk";
            } else {
                res += "unk";
            }
        }
        if(res.empty()) return fallback_copy(stoks);
        return res;
    }

    string fallback_copy(const vector<string> &stoks){
        if(stoks.empty()) return "the";
        string res;
        for(size_t i=0;i<stoks.size();i++){ if(i) res.push_back(' '); res += stoks[i]; }
        return res;
    }

    string translate_line(const string &line){
        // split whitespace
        vector<string> toks;
        size_t i=0, n=line.size();
        while(i<n){
            while(i<n && (line[i]==' '||line[i]=='\t'||line[i]=='\r'||line[i]=='\n')) i++;
            size_t j=i;
            while(j<n && !(line[j]==' '||line[j]=='\t'||line[j]=='\r'||line[j]=='\n')) j++;
            if(j>i) toks.push_back(line.substr(i,j-i));
            i=j;
        }
        if(toks.empty()) return "the";
        if(toks.size() <= 120) return translate_chunk(toks);
        // split into chunks <=120 at punctuation if possible
        string res;
        size_t pos=0;
        while(pos<toks.size()){
            size_t end=min(toks.size(), pos+120);
            if(end<toks.size()){
                size_t best=end;
                for(size_t k=end; k>pos+int((end-pos)/2); k--){
                    const string &t=toks[k-1];
                    if(t=="."||t==","||t==";"||t==":"||t=="?"||t=="!"){ best=k; break; }
                }
                end=best;
            }
            vector<string> chunk(toks.begin()+pos, toks.begin()+end);
            string part=translate_chunk(chunk);
            if(!res.empty()) res.push_back(' ');
            res += part;
            pos=end;
        }
        return res;
    }
};

int main(int argc, char** argv){
    if(argc<6){
        fprintf(stderr,"usage: decode lm.bin pt.bin src_vocab.txt tgt_vocab.txt lex_en_de.bin input.de output.en [beam window lpef lpfe lexef lexfe phrase wp dist copy fc count f0 f1 f2 f3 lmw oov_alt nthreads]\n");
        return 1;
    }
    double t0=now_sec();
    string lmp=argv[1], ptp=argv[2], svp=argv[3], tvp=argv[4], lexp=argv[5], inp=argv[6], outp=argv[7];
    int beam = argc>8? atoi(argv[8]) : 50;
    int window = argc>9? atoi(argv[9]) : 5;
    Weights W;
    if(argc>10) W.lpef=atof(argv[10]);
    if(argc>11) W.lpfe=atof(argv[11]);
    if(argc>12) W.lexef=atof(argv[12]);
    if(argc>13) W.lexfe=atof(argv[13]);
    if(argc>14) W.phrase=atof(argv[14]);
    if(argc>15) W.wp=atof(argv[15]);
    if(argc>16) W.dist=atof(argv[16]);
    if(argc>17) W.copy=atof(argv[17]);
    if(argc>18) W.fc=atof(argv[18]);
    if(argc>19) W.count=atof(argv[19]);
    if(argc>20) W.f0=atof(argv[20]);
    if(argc>21) W.f1=atof(argv[21]);
    if(argc>22) W.f2=atof(argv[22]);
    if(argc>23) W.f3=atof(argv[23]);
    if(argc>24) W.lmw=atof(argv[24]);
    if(argc>25) W.oov_alt=atof(argv[25]);
    int nthreads = argc>26? atoi(argv[26]) : 4;
    LMTable lm; lm.load(lmp.c_str());
    PhraseTable pt; pt.load(ptp.c_str());
    LexTable lex; lex.load(lexp.c_str());
    vector<string> src_words, tgt_words;
    { ifstream f(svp); string s; while(getline(f,s)){ if(!s.empty() && s.back()=='\r') s.pop_back(); src_words.push_back(s); } }
    { ifstream f(tvp); string s; while(getline(f,s)){ if(!s.empty() && s.back()=='\r') s.pop_back(); tgt_words.push_back(s); } }
    unordered_map<string,uint32_t> src_map, tgt_map;
    src_map.reserve(src_words.size()*2); tgt_map.reserve(tgt_words.size()*2);
    for(uint32_t i=0;i<src_words.size();i++) src_map.emplace(src_words[i], i);
    for(uint32_t i=0;i<tgt_words.size();i++) tgt_map.emplace(tgt_words[i], i);
    fprintf(stderr,"[decode] loaded lm=%u nodes pt=%u src %u opts lex=%u words (src %zu tgt %zu) t=%.2f\n", lm.num_nodes, pt.num_src, pt.num_opts, lex.nsrc, src_words.size(), tgt_words.size(), now_sec()-t0);
    // read lines
    vector<string> lines;
    { ifstream f(inp); string s; while(getline(f,s)){ if(!s.empty() && s.back()=='\r') s.pop_back(); lines.push_back(s); } }
    int N=lines.size();
    vector<string> results(N);
    atomic<int> next_idx(0);
    atomic<int> done_cnt(0);
    auto worker_fn=[&](int tid){
        Worker w(lm, pt, lex, src_map, tgt_map, tgt_words, W, beam, window);
        while(true){
            int idx=next_idx.fetch_add(1);
            if(idx>=N) break;
            results[idx]=w.translate_line(lines[idx]);
            int d=done_cnt.fetch_add(1)+1;
            if(d%1000==0) fprintf(stderr,"[decode] %d/%d t=%.1f\n",d,N,now_sec()-t0);
        }
    };
    vector<thread> threads;
    for(int t=0;t<nthreads;t++) threads.emplace_back(worker_fn, t);
    for(auto &th: threads) th.join();
    FILE* fo=open_w(outp.c_str());
    for(int i=0;i<N;i++){
        fputs(results[i].c_str(), fo);
        fputc('\n', fo);
    }
    fclose(fo);
    fprintf(stderr,"[decode] done N=%d t=%.2f\n",N,now_sec()-t0);
    return 0;
}
