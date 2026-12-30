#include "common.h"
#include <chrono>
#include <numeric>
using namespace std;
static inline double now_sec(){ using namespace std::chrono; return duration<double>(steady_clock::now().time_since_epoch()).count(); }

struct LexTable {
    uint32_t nsrc=0, ntgt=0, K=0;
    vector<uint32_t> row_start;
    vector<uint32_t> ids;
    vector<float> probs;
    vector<float> null_prob;
    void load(const char* path){
        FILE* f=open_r(path);
        nsrc=read_u32(f); ntgt=read_u32(f); K=read_u32(f);
        row_start.resize(nsrc+1);
        vector<pair<uint32_t,float>> tmp;
        ids.clear(); probs.clear();
        row_start[0]=0;
        for(uint32_t s=0;s<nsrc;s++){
            uint16_t n; if(fread(&n,2,1,f)!=1){fprintf(stderr,"lex read err\n"); exit(1);}
            tmp.resize(n);
            for(uint16_t k=0;k<n;k++){ uint32_t id=read_u32(f); float p=read_f32(f); tmp[k]={id,p}; }
            sort(tmp.begin(), tmp.end(), [](const auto&a,const auto&b){return a.first<b.first;});
            for(auto &pr: tmp){ ids.push_back(pr.first); probs.push_back(pr.second); }
            row_start[s+1]=ids.size();
        }
        null_prob.resize(ntgt);
        if(fread(null_prob.data(),4,ntgt,f)!=(size_t)ntgt){ fprintf(stderr,"lex null read err\n"); exit(1); }
        fclose(f);
    }
    inline float get(uint32_t src, uint32_t tgt) const {
        uint32_t a=row_start[src], b=row_start[src+1];
        // binary search by id
        while(a<b){
            uint32_t mid=(a+b)>>1;
            uint32_t id=ids[mid];
            if(id==tgt) return probs[mid];
            if(id<tgt) a=mid+1; else b=mid;
        }
        return 0.0f;
    }
    inline pair<uint32_t,float> top1(uint32_t src) const {
        uint32_t a=row_start[src], b=row_start[src+1];
        uint32_t bestid=0; float bestp=0;
        for(uint32_t k=a;k<b;k++) if(probs[k]>bestp){ bestp=probs[k]; bestid=ids[k]; }
        return {bestid,bestp};
    }
};

struct PairRec {
    uint32_t sid;
    uint32_t tid;
    uint32_t count;
    float lex_ef;
    float lex_fe;
    uint32_t slen;
};

static inline uint32_t get_sid(FlatMap<uint32_t>& src_map, vector<uint64_t>& src_hash, FlatMap<uint32_t>& pair_map, uint64_t fh){
    bool ins;
    uint32_t sid = src_map.get_or_insert(fh, (uint32_t)src_hash.size(), ins);
    if(ins) src_hash.push_back(fh);
    return sid;
}

int main(int argc, char** argv){
    if(argc < 11){
        fprintf(stderr,"usage: extract src.ids tgt.ids fwd.align bwd.align lex_en_de.bin lex_de_en.bin outprefix max_f max_e prune_k [align_mode]\n");
        return 1;
    }
    string sp=argv[1], tp=argv[2], fa=argv[3], ba=argv[4], lef=argv[5], leb=argv[6], outp=argv[7];
    int MAXF=atoi(argv[8]), MAXE=atoi(argv[9]), PRUNE=atoi(argv[10]);
    int ALIGN_MODE = argc>11 ? atoi(argv[11]) : 2; // 0 intersect 1 growdiag 2 growdiag-final-and 3 growdiag-final 4 union
    float UNALIGNED_W = argc>12 ? (float)atof(argv[12]) : 1.0f;
    uint32_t MIN_COUNT = argc>13 ? (uint32_t)atoi(argv[13]) : 1;
    double DISCOUNT = argc>14 ? atof(argv[14]) : 0.0;
    double t0=now_sec();
    IdData src=load_ids(sp.c_str()), tgt=load_ids(tp.c_str());
    uint32_t N=src.N;
    uint32_t Vs=0,Vt=0; for(auto x:src.tok) if(x+1>Vs) Vs=x+1; for(auto x:tgt.tok) if(x+1>Vt) Vt=x+1;
    LexTable Lf, Lb;
    Lf.load(lef.c_str()); Lb.load(leb.c_str());
    fprintf(stderr,"[extract] loaded data+lex Vs=%u Vt=%u t=%.2f (lex rows %u/%u)\n",Vs,Vt,now_sec()-t0,Lf.nsrc,Lb.nsrc);
    FILE* ff=open_r(fa.c_str()); FILE* fb=open_r(ba.c_str());
    uint32_t Nfa=read_u32(ff), Nfb=read_u32(fb);
    if(Nfa!=N || Nfb!=N){ fprintf(stderr,"align N mismatch\n"); return 1; }

    FlatMap<uint32_t> src_map; src_map.init(1<<20);
    FlatMap<uint32_t> tgt_map; tgt_map.init(1<<20);
    FlatMap<uint32_t> pair_map; pair_map.init(1<<22);
    vector<uint64_t> src_hash; src_hash.reserve(2000000);
    vector<uint32_t> src_count; src_count.reserve(2000000);
    vector<uint32_t> tgt_off, tgt_len, tgt_count, tgt_pool;
    tgt_off.reserve(2000000); tgt_len.reserve(2000000); tgt_count.reserve(2000000); tgt_pool.reserve(5000000);
    vector<PairRec> pairs; pairs.reserve(4000000);

    vector<uint8_t> A, B, F;
    vector<float> mat_f, mat_b;
    vector<float> null_e, null_f;

    auto read_al_sentence=[&](FILE* f, uint32_t I, uint32_t J, vector<uint8_t>& mat)->uint32_t{
        uint32_t cnt=read_u32(f);
        for(uint32_t k=0;k<cnt;k++){
            uint16_t a,b; if(fread(&a,2,1,f)!=1||fread(&b,2,1,f)!=1){fprintf(stderr,"al read err\n"); exit(1);}
            if(a<I && b<J) mat[(size_t)a*J+b]=1;
        }
        return cnt;
    };

    size_t total_occ_phrases=0;
    for(uint32_t s=0;s<N;s++){
        uint32_t I=src.off[s+1]-src.off[s];
        uint32_t J=tgt.off[s+1]-tgt.off[s];
        size_t sz=(size_t)I*J;
        A.assign(sz,0); B.assign(sz,0); F.assign(sz,0);
        read_al_sentence(ff,I,J,A);
        read_al_sentence(fb,I,J,B);
        // symmetrize
        for(size_t k=0;k<sz;k++) if(A[k] && B[k]) F[k]=1;
        if(ALIGN_MODE==1 || ALIGN_MODE==2 || ALIGN_MODE==3){
            bool changed=true;
            int rounds=0;
            while(changed && rounds<20){
                changed=false; rounds++;
                for(uint32_t i=0;i<I;i++){
                    for(uint32_t j=0;j<J;j++){
                        size_t idx=(size_t)i*J+j;
                        if(F[idx]) continue;
                        if(!(A[idx]||B[idx])) continue;
                        bool nbr=false;
                        if(i>0 && j>0 && F[(size_t)(i-1)*J+(j-1)]) nbr=true;
                        if(i>0 && F[(size_t)(i-1)*J+j]) nbr=true;
                        if(j>0 && F[(size_t)i*J+(j-1)]) nbr=true;
                        if(i+1<I && j+1<J && F[(size_t)(i+1)*J+(j+1)]) nbr=true;
                        if(i+1<I && F[(size_t)(i+1)*J+j]) nbr=true;
                        if(j+1<J && F[(size_t)i*J+(j+1)]) nbr=true;
                        if(nbr){ F[idx]=1; changed=true; }
                    }
                }
            }
            if(ALIGN_MODE==2 || ALIGN_MODE==3){
                // final pass
                vector<uint8_t> rowused(I,0), colused(J,0);
                for(uint32_t i=0;i<I;i++) for(uint32_t j=0;j<J;j++) if(F[(size_t)i*J+j]){ rowused[i]=1; colused[j]=1; }
                for(uint32_t i=0;i<I;i++){
                    for(uint32_t j=0;j<J;j++){
                        size_t idx=(size_t)i*J+j;
                        if(F[idx] || !(A[idx]||B[idx])) continue;
                        bool add = (ALIGN_MODE==2) ? (!rowused[i] && !colused[j]) : (!rowused[i] || !colused[j]);
                        if(add){ F[idx]=1; rowused[i]=1; colused[j]=1; }
                    }
                }
            }
        } else if(ALIGN_MODE==4){
            for(size_t k=0;k<sz;k++) if(A[k]||B[k]) F[k]=1;
        }
        // precompute lexical matrices
        const uint32_t* sp=&src.tok[src.off[s]];
        const uint32_t* tp=&tgt.tok[tgt.off[s]];
        mat_f.resize(sz); mat_b.resize(sz);
        null_e.resize(J); null_f.resize(I);
        for(uint32_t j=0;j<J;j++) null_e[j]=Lf.null_prob[tp[j]];
        for(uint32_t i=0;i<I;i++) null_f[i]=Lb.null_prob[sp[i]];
        for(uint32_t i=0;i<I;i++){
            for(uint32_t j=0;j<J;j++){
                size_t idx=(size_t)i*J+j;
                mat_f[idx]=Lf.get(sp[i],tp[j]);
                mat_b[idx]=Lb.get(tp[j],sp[i]);
            }
        }
        // extract
        for(uint32_t i1=0;i1<I;i1++){
            int minj=(int)J, maxj=-1;
            uint32_t i2max=min<uint32_t>(I, i1+MAXF);
            for(uint32_t i2=i1;i2<i2max;i2++){
                for(uint32_t j=0;j<J;j++){
                    if(F[(size_t)i2*J+j]){ if((int)j<minj) minj=j; if((int)j>maxj) maxj=j; }
                }
                if(maxj<0) continue;
                int corelen=maxj-minj+1;
                if(corelen>MAXE) continue;
                // check core target j have no alignment outside source span
                bool coreok=true;
                for(int j=minj;j<=maxj && coreok;j++){
                    for(uint32_t i=0;i<I;i++){
                        if((i<i1||i>i2) && F[(size_t)i*J+j]){ coreok=false; break; }
                    }
                }
                if(!coreok) continue;
                int extra=MAXE-corelen;
                int leftlim=min<int>(minj, extra);
                int rightlim=min<int>((int)J-1-maxj, extra);
                // precompute left allowed extension lengths
                for(int l=0;l<=leftlim;l++){
                    int j1=minj-l;
                    if(l>0){
                        // check target j1 not aligned outside source
                        bool allowed=true;
                        for(uint32_t i=0;i<I;i++){
                            if((i<i1||i>i2) && F[(size_t)i*J+j1]){ allowed=false; break; }
                        }
                        if(!allowed) break;
                    }
                    int maxr=min(rightlim, MAXE-(j1?(maxj-j1+1):(maxj-j1+1)) );
                    // Actually total len = (maxj-j1+1)+r <= MAXE
                    int maxr2=MAXE-(maxj-j1+1);
                    if(maxr2>rightlim) maxr2=rightlim;
                    for(int r=0;r<=maxr2;r++){
                        int j2=maxj+r;
                        if(r>0){
                            bool allowed=true;
                            for(uint32_t i=0;i<I;i++){
                                if((i<i1||i>i2) && F[(size_t)i*J+j2]){ allowed=false; break; }
                            }
                            if(!allowed) break;
                        }
                        // emit phrase pair
                        // hashes
                        uint64_t fh=hash_phrase(sp+i1, (int)(i2-i1+1));
                        uint64_t eh=hash_phrase(tp+j1, j2-j1+1);
                        // lexical weights
                        float lexef=0, lexfe=0;
                        for(int j=j1;j<=j2;j++){
                            bool has=false; float best=0;
                            for(uint32_t i=i1;i<=i2;i++){
                                if(F[(size_t)i*J+j]){ has=true; float v=mat_f[(size_t)i*J+j]; if(v>best) best=v; }
                            }
                            if(has){ if(best<1e-7f) best=1e-7f; } else { best=UNALIGNED_W; }
                            lexef += logf(best);
                        }
                        for(uint32_t i=i1;i<=i2;i++){
                            bool has=false; float best=0;
                            for(int j=j1;j<=j2;j++){
                                if(F[(size_t)i*J+j]){ has=true; float v=mat_b[(size_t)i*J+j]; if(v>best) best=v; }
                            }
                            if(has){ if(best<1e-7f) best=1e-7f; } else { best=UNALIGNED_W; }
                            lexfe += logf(best);
                        }
                        uint64_t pkey=combine_hashes(fh,eh);
                        bool ins;
                        uint32_t pid=pair_map.get_or_insert(pkey, (uint32_t)pairs.size(), ins);
                        if(!ins){
                            PairRec &pr=pairs[pid];
                            pr.count++;
                            pr.lex_ef += lexef;
                            pr.lex_fe += lexfe;
                            src_count[pr.sid]++;
                            tgt_count[pr.tid]++;
                        } else {
                            uint32_t sid=get_sid(src_map, src_hash, pair_map, fh);
                            if(sid>=src_count.size()){ src_count.push_back(0); }
                            bool ti;
                            uint32_t tid=tgt_map.get_or_insert(eh, (uint32_t)tgt_off.size(), ti);
                            if(ti){
                                tgt_off.push_back((uint32_t)tgt_pool.size());
                                uint16_t l=(uint16_t)(j2-j1+1);
                                tgt_len.push_back(l);
                                tgt_count.push_back(0);
                                tgt_pool.insert(tgt_pool.end(), tp+j1, tp+j2+1);
                            }
                            PairRec pr; pr.sid=sid; pr.tid=tid; pr.count=1; pr.lex_ef=lexef; pr.lex_fe=lexfe; pr.slen=(uint32_t)(i2-i1+1);
                            pairs.push_back(pr);
                            src_count[sid]++;
                            tgt_count[tid]++;
                        }
                        total_occ_phrases++;
                    }
                }
            }
        }
        if((s&32767)==0 && s>0) fprintf(stderr,"[extract] s=%u phrases=%zu pairs=%zu tgtphr=%zu srcphr=%zu t=%.2f\n",s,total_occ_phrases,pairs.size(),tgt_off.size(),src_hash.size(),now_sec()-t0);
    }
    fclose(ff); fclose(fb);
    fprintf(stderr,"[extract] raw done occ=%zu unique_pairs=%zu srcphr=%zu tgtphr=%zu tgtpool=%zu t=%.2f\n",total_occ_phrases,pairs.size(),src_hash.size(),tgt_off.size(),tgt_pool.size(),now_sec()-t0);
    // free maps no longer needed
    pair_map.keys.clear(); pair_map.keys.shrink_to_fit(); pair_map.vals.clear(); pair_map.vals.shrink_to_fit();
    src_map.keys.clear(); src_map.keys.shrink_to_fit(); src_map.vals.clear(); src_map.vals.shrink_to_fit();
    tgt_map.keys.clear(); tgt_map.keys.shrink_to_fit(); tgt_map.vals.clear(); tgt_map.vals.shrink_to_fit();

    uint32_t nsrc=src_hash.size();
    // build CSR pairs by sid
    vector<uint32_t> off(nsrc+1,0);
    for(auto &pr: pairs) off[pr.sid+1]++;
    for(uint32_t i=0;i<nsrc;i++) off[i+1]+=off[i];
    vector<uint32_t> cur=off;
    vector<uint32_t> bysid(pairs.size());
    for(uint32_t pid=0;pid<pairs.size();pid++){ bysid[cur[pairs[pid].sid]++]=pid; }
    vector<uint32_t>().swap(cur);
    // prune and build options
    struct OptOut { uint32_t tgt_off; uint16_t tgt_len; uint16_t pad; float lp_ef, lp_fe, lex_ef, lex_fe; float log_count; float f0, f1, f2, f3, f4, f5; };
    vector<OptOut> opts;
    vector<uint32_t> src_order(nsrc); iota(src_order.begin(),src_order.end(),0);
    sort(src_order.begin(),src_order.end(),[&](uint32_t a,uint32_t b){return src_hash[a]<src_hash[b];});
    struct SrcOut { uint64_t hash; uint32_t start; uint32_t count; };
    vector<SrcOut> src_out; src_out.reserve(nsrc);
    vector<uint32_t> tmpids;
    uint64_t kept=0, kept_src=0;
    for(uint32_t oi=0; oi<nsrc; oi++){
        uint32_t sid=src_order[oi];
        uint32_t a=off[sid], b=off[sid+1];
        tmpids.clear();
        for(uint32_t k=a;k<b;k++){ uint32_t pid=bysid[k]; if(pairs[pid].count >= MIN_COUNT) tmpids.push_back(pid); }
        if((int)tmpids.size() > PRUNE){
            partial_sort(tmpids.begin(), tmpids.begin()+PRUNE, tmpids.end(), [&](uint32_t x,uint32_t y){ return pairs[x].count>pairs[y].count; });
            tmpids.resize(PRUNE);
        }
        // sort kept by count desc (for decoder? optional)
        sort(tmpids.begin(), tmpids.end(), [&](uint32_t x,uint32_t y){ return pairs[x].count>pairs[y].count; });
        uint32_t start=(uint32_t)opts.size();
        uint32_t cnt=0;
        double cf=src_count[sid];
        for(uint32_t pid: tmpids){
            PairRec &pr=pairs[pid];
            double c=pr.count;
            double ce=tgt_count[pr.tid];
            OptOut o;
            o.tgt_off=tgt_off[pr.tid];
            o.tgt_len=tgt_len[pr.tid];
            o.pad=0;
            double numc = c - DISCOUNT; if(numc < 1e-3) numc = 1e-3;
            o.lp_ef=(float)log(numc/cf);
            o.lp_fe=(float)log(numc/ce);
            o.lex_ef=pr.lex_ef/(float)c;
            o.lex_fe=pr.lex_fe/(float)c;
            o.log_count=(float)log(c);
            o.f0=(float)log((double)min<uint32_t>(pr.count,10));
            o.f1=(float)pr.slen;
            o.f2=(pr.count==1)?1.0f:0.0f;
            o.f3=(pr.count==2)?1.0f:0.0f;
            o.f4=0.0f; o.f5=0.0f;
            opts.push_back(o);
            cnt++;
        }
        if(cnt>0){
            src_out.push_back(SrcOut{src_hash[sid], start, cnt});
            kept += cnt; kept_src++;
        }
    }
    fprintf(stderr,"[extract] pruned options=%llu from_src=%llu t=%.2f\n",(unsigned long long)kept,(unsigned long long)kept_src,now_sec()-t0);
    // write binary phrase table
    string outpath=outp;
    FILE* fo=open_w(outpath.c_str());
    write_u32(fo, (uint32_t)MAXF); write_u32(fo,(uint32_t)MAXE);
    write_u32(fo, (uint32_t)src_out.size());
    write_u32(fo, (uint32_t)opts.size());
    write_u32(fo, (uint32_t)tgt_pool.size());
    for(auto &s: src_out){ write_u64(fo,s.hash); write_u32(fo,s.start); write_u32(fo,s.count); }
    for(auto &o: opts){ write_u32(fo,o.tgt_off); fwrite(&o.tgt_len,2,1,fo); fwrite(&o.pad,2,1,fo); write_f32(fo,o.lp_ef); write_f32(fo,o.lp_fe); write_f32(fo,o.lex_ef); write_f32(fo,o.lex_fe); write_f32(fo,o.log_count); write_f32(fo,o.f0); write_f32(fo,o.f1); write_f32(fo,o.f2); write_f32(fo,o.f3); write_f32(fo,o.f4); write_f32(fo,o.f5); }
    fwrite(tgt_pool.data(),4,tgt_pool.size(),fo);
    fclose(fo);
    fprintf(stderr,"[extract] wrote %s size_opts=%zu tgtpool=%zu t=%.2f\n",outpath.c_str(),opts.size(),tgt_pool.size(),now_sec()-t0);
    return 0;
}
