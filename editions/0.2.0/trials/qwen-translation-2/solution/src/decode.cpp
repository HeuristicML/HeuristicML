// Phrase-based stack decoder with KN LM, distortion limit, future-cost pruning.
#include "common.h"
struct Opt { uint32_t tgt_off; uint8_t tgt_len; float f[5]; float tm_score; float uni_sum; };
struct Group { uint32_t start; uint16_t cnt; };
struct LMTable {
    vector<uint64_t> keys; vector<float> prob, bo; size_t mask;
    void load(FILE* f){ uint64_t sz; fread(&sz,8,1,f); size_t n=1; while(n<sz*2) n<<=1; keys.assign(n,0); prob.assign(n,0); bo.assign(n,0); mask=n-1;
        for(uint64_t i=0;i<sz;i++){ uint64_t k; float p,b; fread(&k,8,1,f); fread(&p,4,1,f); fread(&b,4,1,f);
            size_t pos=FlatHash::hsh(k)&mask; while(keys[pos]!=0) pos=(pos+1)&mask; keys[pos]=k; prob[pos]=p; bo[pos]=b; } }
    inline int find(uint64_t k) const { size_t p=FlatHash::hsh(k)&mask; while(keys[p]!=0){ if(keys[p]==k) return (int)p; p=(p+1)&mask;} return -1; }
};
struct Hyp {
    uint64_t cov[3]; float score; uint32_t lm[4]; int last_end;
    int32_t prev; int32_t opt_idx; int16_t src_start; uint8_t src_len; int16_t copy_idx;
    float f[9];
};
static const int MAXLEN=7;
struct Model {
    Vocab sv,tv; uint32_t UNK,BOS,EOS;
    vector<Opt> opts; vector<uint32_t> tgt_ids; vector<Group> groups; FlatHash gmap;
    LMTable lm[6]; float unk_lp;
    float w[9];
    void load(const string& dir){
        sv.load(dir+"/deen.svocab"); tv.load(dir+"/deen.tvocab");
        UNK=tv.words.size(); BOS=UNK+1; EOS=UNK+2;
        FILE* f=fopen((dir+"/phrases.bin").c_str(),"rb");
        uint64_t ng; fread(&ng,8,1,f);
        groups.resize(ng); gmap.init(ng+1);
        for(uint64_t g=0;g<ng;g++){
            uint64_t sh; uint32_t no; fread(&sh,8,1,f); fread(&no,4,1,f);
            groups[g].start=opts.size(); groups[g].cnt=no; gmap.set(sh,g);
            for(uint32_t o=0;o<no;o++){
                Opt op; uint8_t tl; fread(&tl,1,1,f); op.tgt_len=tl; op.tgt_off=tgt_ids.size();
                tgt_ids.resize(tgt_ids.size()+tl); fread(tgt_ids.data()+op.tgt_off,4,tl,f);
                fread(op.f,4,5,f); opts.push_back(op);
            }
        }
        fclose(f);
        f=fopen((dir+"/lm5.bin").c_str(),"rb"); uint32_t ord; fread(&ord,4,1,f);
        for(int n=1;n<=ord;n++) lm[n].load(f); fclose(f);
        int ui=M_lm1_find(UNK); unk_lp=ui>=0?lm[1].prob[ui]:-15.0f;
        FILE* wf=fopen((dir+"/weights.txt").c_str(),"r");
        if(wf){ for(int i=0;i<9;i++) fscanf(wf,"%f",&w[i]); fclose(wf);} else { float dw[9]={0.25,0.25,0.25,0.25,0,1,-0.3,-0.5,0}; memcpy(w,dw,sizeof(dw)); }
        for(auto&op:opts){
            float tm=0; for(int i=0;i<5;i++) tm+=w[i]*op.f[i]; tm+=w[7]*op.tgt_len+w[8];
            op.tm_score=tm;
            float us=0; for(int t=0;t<op.tgt_len;t++){ us+=uni_lp(tgt_ids[op.tgt_off+t]); }
            op.uni_sum=us;
        }
        fprintf(stderr,"model: %zu groups %zu opts\n",groups.size(),opts.size());
    }
    int M_lm1_find(uint32_t id) const { return lm[1].find(seq_hash(&id,1)); }
    inline float uni_lp(uint32_t id) const { int i=M_lm1_find(id); return i>=0?lm[1].prob[i]:unk_lp; }
    inline float lm_prob(const uint32_t* ctx,uint32_t w) const {
        float lp=0; uint32_t ids[5];
        for(int n=5;n>=2;n--){
            int c=n-1; for(int i=0;i<c;i++) ids[i]=ctx[4-c+i]; ids[c]=w;
            int i=lm[n].find(seq_hash(ids,n));
            if(i>=0) return lp+lm[n].prob[i];
            int b=lm[c].find(seq_hash(ids,c));
            if(b>=0) lp+=lm[c].bo[b];
        }
        int i=lm[1].find(seq_hash(&w,1));
        return lp+(i>=0?lm[1].prob[i]:unk_lp);
    }
};
struct Decoder {
    const Model& M; int BEAM, DL; float ALPHA;
    Decoder(const Model&m,int beam,int dl):M(m),BEAM(beam),DL(dl),ALPHA(18.0f){}
    vector<vector<uint32_t>> span_opts;
    vector<Opt> lopts; vector<uint32_t> ltgt; vector<string> extra;
    vector<vector<float>> spanScore, icost;
    vector<Hyp> pool; vector<vector<uint32_t>> stacks;
    vector<unordered_map<uint64_t,uint32_t>> rec;
    uint64_t fullmask[3];
    inline bool cov_bit(const uint64_t* c,int p) const { return (c[p>>6]>>(p&63))&1; }
    inline bool span_free(const uint64_t* c,int s,int l) const { for(int p=s;p<s+l;p++) if(cov_bit(c,p)) return false; return true; }
    inline void set_span(uint64_t* c,int s,int l) const { for(int p=s;p<s+l;p++) c[p>>6]|=1ULL<<(p&63); }
    float future(const uint64_t* c,int J) const {
        float f=0; int s=0;
        while(s<J){ if(cov_bit(c,s)){s++;continue;} int e=s; while(e<J&&!cov_bit(c,e)) e++; f+=icost[s][e]; s=e; }
        return f;
    }
    uint64_t rkey(const Hyp& h) const {
        uint64_t k=h.cov[0]*0x9e3779b97f4a7c15ULL ^ h.cov[1]*0xc2b2ae3d27d4eb4fULL ^ h.cov[2]*0x165667b19e3779f9ULL;
        for(int i=0;i<4;i++) k=k*0xff51afd7ed558ccdULL + h.lm[i]+1;
        k=k*0x9e3779b97f4a7c15ULL + h.last_end+7;
        return k;
    }
    void push(Hyp& nh,int c){
        uint64_t k=rkey(nh);
        auto& mp=rec[c];
        auto it=mp.find(k);
        if(it!=mp.end()){ uint32_t oi=it->second; if(pool[oi].score>=nh.score) return; pool[oi]=nh; return; }
        uint32_t ni=pool.size(); pool.push_back(nh); mp[k]=ni; stacks[c].push_back(ni);
    }
    string ids2str(const vector<uint32_t>& ids) const {
        string s; for(uint32_t id:ids){ if(id<M.tv.words.size()) s+=M.tv.words[id]; else s+=extra[id-M.tv.words.size()]; s+=' '; }
        if(!s.empty()) s.pop_back(); return s;
    }
    vector<uint32_t> decode(const vector<string>& toks,int nbest,vector<pair<vector<float>,string>>*cands){
        int J=toks.size();
        for(int b=0;b<3;b++){ int bits=J-b*64; if(bits<=0) fullmask[b]=0; else if(bits>=64) fullmask[b]=~0ULL; else fullmask[b]=(1ULL<<bits)-1; }
        span_opts.assign(J*MAXLEN,{}); lopts.clear(); ltgt.clear(); extra.clear();
        for(int s=0;s<J;s++){
            uint32_t sid=UINT32_MAX; auto it=M.sv.map.find(toks[s]); if(it!=M.sv.map.end()) sid=it->second;
            for(int l=1;l<=MAXLEN&&s+l<=J;l++){
                uint32_t ids[MAXLEN]; bool ok=sid!=UINT32_MAX; ids[0]=sid;
                if(ok) for(int p=1;p<l;p++){ auto i2=M.sv.map.find(toks[s+p]); if(i2==M.sv.map.end()){ok=false;break;} ids[p]=i2->second; }
                if(!ok) break;
                uint32_t g=M.gmap.get(seq_hash(ids,l));
                if(g!=UINT32_MAX){ auto&gr=M.groups[g]; auto&v=span_opts[s*MAXLEN+l-1];
                    for(uint32_t o=0;o<gr.cnt;o++) v.push_back(gr.start+o); }
            }
            if(span_opts[s*MAXLEN].empty()){
                Opt op; op.tgt_len=1; op.tgt_off=ltgt.size();
                uint32_t tid; auto i2=M.tv.map.find(toks[s]); tid=(i2==M.tv.map.end())?M.UNK:i2->second;
                ltgt.push_back(tid); extra.push_back(toks[s]);
                op.f[0]=op.f[1]=op.f[2]=op.f[3]=log(1e-5f); op.f[4]=0;
                float tm=0; for(int i=0;i<5;i++) tm+=M.w[i]*op.f[i]; tm+=M.w[7]+M.w[8];
                op.tm_score=tm; op.uni_sum=M.uni_lp(tid);
                int oi=lopts.size(); lopts.push_back(op);
                span_opts[s*MAXLEN].push_back(0x80000000u|oi);
            }
        }
        spanScore.assign(J+1,vector<float>(MAXLEN+1,-1e30f));
        for(int s=0;s<J;s++) for(int l=1;l<=MAXLEN&&s+l<=J;l++){
            auto&v=span_opts[s*MAXLEN+l-1]; if(v.empty()) continue;
            float best=-1e30f;
            for(uint32_t oi:v){ const Opt&op=(oi&0x80000000u)?lopts[oi&0x7fffffffu]:M.opts[oi];
                float sc=op.tm_score+M.w[5]*op.uni_sum; if(sc>best) best=sc; }
            spanScore[s][l]=best;
        }
        icost.assign(J+1,vector<float>(J+1,1e30f));
        for(int s=0;s<=J;s++) icost[s][s]=0;
        for(int len=1;len<=J;len++) for(int s=0;s+len<=J;s++){
            float best=1e30f;
            for(int l=1;l<=min(MAXLEN,len);l++){ if(spanScore[s][l]<-1e29f) continue;
                float v=spanScore[s][l]+icost[s+l][s+len]; if(v<best) best=v; }
            icost[s][s+len]=best;
        }
        pool.clear(); pool.reserve(100000);
        stacks.assign(J+1,{}); rec.assign(J+1,{});
        Hyp h0{}; h0.score=0; h0.last_end=0; h0.prev=-1; h0.opt_idx=-1; h0.copy_idx=-1;
        for(int i=0;i<4;i++) h0.lm[i]=M.BOS;
        pool.push_back(h0); stacks[0].push_back(0);
        for(int c=0;c<J;c++){
            auto& st=stacks[c]; if(st.empty()) continue;
            vector<pair<float,uint32_t>> pr; pr.reserve(st.size());
            for(uint32_t hi:st){ Hyp&h=pool[hi]; pr.push_back({h.score+future(h.cov,J),hi}); }
            sort(pr.begin(),pr.end(),[](auto&a,auto&b){return a.first>b.first;});
            float top=pr[0].first;
            vector<uint32_t> keep;
            for(auto&p:pr){ if((int)keep.size()>=BEAM) break; if(p.first<top-ALPHA) break; keep.push_back(p.second); }
            st.swap(keep);
            for(uint32_t hi:st){
                Hyp h=pool[hi];
                int unb=0;
                for(int s=0;s<J;s++){
                    if(cov_bit(h.cov,s)) continue;
                    if(unb>DL) break;
                    for(int l=1;l<=MAXLEN&&s+l<=J;l++){
                        auto&v=span_opts[s*MAXLEN+l-1]; if(v.empty()) continue;
                        if(!span_free(h.cov,s,l)) break;
                        int d=(s>=h.last_end)?(s-h.last_end):(h.last_end-s);
                        for(uint32_t oi:v){
                            bool iscopy=oi&0x80000000u;
                            uint32_t li=oi&0x7fffffffu;
                            const Opt&op=iscopy?lopts[li]:M.opts[oi];
                            int tl=op.tgt_len;
                            Hyp nh=h;
                            set_span(nh.cov,s,l);
                            nh.last_end=s+l; nh.prev=hi; nh.src_start=s; nh.src_len=l;
                            nh.opt_idx=iscopy?-1:(int32_t)oi; nh.copy_idx=iscopy?(int16_t)li:-1;
                            float lms=0; uint32_t ctx[4]; memcpy(ctx,h.lm,16);
                            for(int t=0;t<tl;t++){
                                uint32_t w=iscopy?ltgt[op.tgt_off]:M.tgt_ids[op.tgt_off+t];
                                lms+=M.lm_prob(ctx,w);
                                ctx[0]=ctx[1];ctx[1]=ctx[2];ctx[2]=ctx[3];ctx[3]=w;
                            }
                            bool full=(nh.cov[0]==fullmask[0])&&(nh.cov[1]==fullmask[1])&&(nh.cov[2]==fullmask[2]);
                            if(full) lms+=M.lm_prob(ctx,M.EOS);
                            memcpy(nh.lm,ctx,16);
                            for(int i=0;i<5;i++) nh.f[i]+=op.f[i];
                            nh.f[5]+=lms; nh.f[6]+=d; nh.f[7]+=tl; nh.f[8]+=1;
                            nh.score=h.score+op.tm_score+M.w[5]*lms+M.w[6]*d;
                            push(nh,c+l);
                        }
                    }
                    unb++;
                }
            }
        }
        auto& st=stacks[J];
        vector<pair<float,uint32_t>> fin;
        for(uint32_t hi:st) fin.push_back({pool[hi].score,hi});
        sort(fin.begin(),fin.end(),[](auto&a,auto&b){return a.first>b.first;});
        auto backtrace=[&](uint32_t hi){
            vector<uint32_t> out; vector<uint32_t> chain;
            while(hi!=0&&pool[hi].prev>=0){ chain.push_back(hi); hi=pool[hi].prev; }
            reverse(chain.begin(),chain.end());
            for(uint32_t ci:chain){ Hyp&h=pool[ci];
                if(h.opt_idx>=0){ const Opt&op=M.opts[h.opt_idx]; for(int t=0;t<op.tgt_len;t++) out.push_back(M.tgt_ids[op.tgt_off+t]); }
                else out.push_back(M.tv.words.size()+h.copy_idx);
            }
            return out;
        };
        if(fin.empty()){ if(getenv("DBG")) fprintf(stderr,"FAIL J=%d stJ1=%zu stJ=%zu\n",J,stacks[J-1].size(),stacks[J].size()); vector<uint32_t> best; for(auto&t:toks){ auto it=M.tv.map.find(t); best.push_back(it==M.tv.map.end()?M.UNK:it->second);} extra=toks; return best; }
        vector<uint32_t> best=backtrace(fin[0].second);
        if(cands){
            set<string> seen;
            for(auto&p:fin){
                if((int)cands->size()>=nbest) break;
                auto ids=backtrace(p.second);
                string s=ids2str(ids);
                if(seen.count(s)) continue; seen.insert(s);
                cands->push_back({vector<float>(pool[p.second].f,pool[p.second].f+9),s});
            }
        }
        return best;
    }
};
int main(int argc,char**argv){
    if(argc<3){fprintf(stderr,"usage: decode src out [--nbest K --nbest-out F --threads T --beam B --dl D --model DIR --limit N]\n");return 1;}
    string srcfn=argv[1],outfn=argv[2],modeldir="model",nbestfn="";
    int nbest=0,threads=4,beam=100,dl=6,limit=0;
    for(int i=3;i<argc;i++){
        if(!strcmp(argv[i],"--nbest")) nbest=atoi(argv[++i]);
        else if(!strcmp(argv[i],"--nbest-out")) nbestfn=argv[++i];
        else if(!strcmp(argv[i],"--threads")) threads=atoi(argv[++i]);
        else if(!strcmp(argv[i],"--beam")) beam=atoi(argv[++i]);
        else if(!strcmp(argv[i],"--dl")) dl=atoi(argv[++i]);
        else if(!strcmp(argv[i],"--model")) modeldir=argv[++i];
        else if(!strcmp(argv[i],"--limit")) limit=atoi(argv[++i]);
    }
    Model M; M.load(modeldir);
    auto lines=read_lines(srcfn);
    int N=lines.size(); if(limit>0&&limit<N) N=limit;
    vector<vector<string>> toks(N);
    for(int i=0;i<N;i++) toks[i]=split_ws(lines[i]);
    vector<string> results(N);
    vector<vector<pair<vector<float>,string>>> cands(nbest>0?N:0);
    atomic<int> next{0};
    auto worker=[&](){
        Decoder dec(M,beam,dl);
        while(true){ int i=next.fetch_add(1); if(i>=N) break;
            if(getenv("DBG")) fprintf(stderr,"sent %d len %zu\n",i,toks[i].size());
            auto ids=dec.decode(toks[i],nbest,nbest>0?&cands[i]:nullptr);
            string s=dec.ids2str(ids);
            if(s.empty()) s=".";
            results[i]=s;
        }
    };
    vector<thread> th; for(int t=0;t<threads;t++) th.emplace_back(worker);
    for(auto&t:th) t.join();
    FILE* f=fopen(outfn.c_str(),"w"); for(int i=0;i<N;i++) fprintf(f,"%s\n",results[i].c_str()); fclose(f);
    if(nbest>0&&!nbestfn.empty()){
        FILE* g=fopen(nbestfn.c_str(),"w");
        for(int i=0;i<N;i++) for(auto&c:cands[i]){
            fprintf(g,"%d\t",i); for(int k=0;k<9;k++) fprintf(g,"%.6f ",c.first[k]); fprintf(g,"\t%s\n",c.second.c_str());
        }
        fclose(g);
    }
    fprintf(stderr,"decoded %d sentences\n",N);
    return 0;
}
