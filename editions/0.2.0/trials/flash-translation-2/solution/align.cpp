#include "common.h"
#include <chrono>
#include <unordered_map>
using namespace std;

static inline double now_sec(){
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

struct AlignConfig {
    int iters = 5;
    float lambda = 4.0f;
    float p_null = 0.08f;
    int K = 256;
};

struct PriorCache {
    float lambda, p_null;
    unordered_map<uint32_t, uint32_t> idx;
    vector<vector<float>> mats;
    PriorCache(float lam, float pn):lambda(lam),p_null(pn){}
    // forward: P(source i | target j) normalized over i, for i=0..I-1, j=0..J-1; matrix layout j*I+i, includes (1-p_null)
    const vector<float>& get_fwd(int I, int J){
        uint32_t key = ((uint32_t)I<<16) | (uint32_t)J;
        auto it = idx.find(key);
        if(it != idx.end()) return mats[it->second];
        vector<float> m((size_t)I*J);
        vector<double> tmp(I);
        for(int j=0;j<J;j++){
            double z=0;
            double jn = (j + 0.5)/J;
            for(int i=0;i<I;i++){
                double in = (i + 0.5)/I;
                double w = exp(-lambda * fabs(in - jn));
                tmp[i]=w; z+=w;
            }
            for(int i=0;i<I;i++) m[(size_t)j*I+i] = (float)((1.0 - p_null) * tmp[i]/z);
        }
        uint32_t id = mats.size();
        mats.push_back(std::move(m));
        idx[key]=id;
        return mats[id];
    }
    // backward: P(target j | source i) normalized over j, layout i*J+j, includes (1-p_null)
    const vector<float>& get_bwd(int I, int J){
        uint32_t key = ((uint32_t)I<<16) | (uint32_t)J | 0x80000000u;
        auto it = idx.find(key);
        if(it != idx.end()) return mats[it->second];
        vector<float> m((size_t)I*J);
        vector<double> tmp(J);
        for(int i=0;i<I;i++){
            double z=0;
            double in = (i + 0.5)/I;
            for(int j=0;j<J;j++){
                double jn = (j + 0.5)/J;
                double w = exp(-lambda * fabs(in - jn));
                tmp[j]=w; z+=w;
            }
            for(int j=0;j<J;j++) m[(size_t)i*J+j] = (float)((1.0 - p_null) * tmp[j]/z);
        }
        uint32_t id = mats.size();
        mats.push_back(std::move(m));
        idx[key]=id;
        return mats[id];
    }
};

int main(int argc, char** argv){
    if(argc < 4){ fprintf(stderr,"usage: align src.ids tgt.ids outprefix [iters] [lambda]\n"); return 1; }
    string srcpath=argv[1], tgtpath=argv[2], outprefix=argv[3];
    AlignConfig cfg;
    if(argc>4) cfg.iters=atoi(argv[4]);
    if(argc>5) cfg.lambda=atof(argv[5]);
    auto t0=now_sec();
    IdData src = load_ids(srcpath.c_str());
    IdData tgt = load_ids(tgtpath.c_str());
    if(src.N != tgt.N){ fprintf(stderr,"N mismatch %u %u\n",src.N,tgt.N); return 1; }
    uint32_t N=src.N;
    uint32_t Vs=0, Vt=0;
    for(auto x: src.tok) if(x+1>Vs) Vs=x+1;
    for(auto x: tgt.tok) if(x+1>Vt) Vt=x+1;
    fprintf(stderr,"[align] N=%u src_tokens=%zu tgt_tokens=%zu Vs=%u Vt=%u t=%.2f\n",N,src.tok.size(),tgt.tok.size(),Vs,Vt,now_sec()-t0);

    vector<uint32_t> occ_off(N+1);
    size_t total_occ=0;
    for(uint32_t s=0;s<N;s++){
        occ_off[s]=total_occ;
        uint64_t I=src.off[s+1]-src.off[s];
        uint64_t J=tgt.off[s+1]-tgt.off[s];
        total_occ += I*J;
    }
    occ_off[N]=total_occ;
    fprintf(stderr,"[align] total cooc pairs %zu\n", total_occ);

    FlatMap<uint32_t> pairmap;
    pairmap.reserve(30000000, 0.72);
    vector<uint32_t> pair_f, pair_e;
    pair_f.reserve(28000000); pair_e.reserve(28000000);
    vector<uint32_t> occ(total_occ);
    uint32_t P=0;
    for(uint32_t s=0;s<N;s++){
        uint32_t I=src.off[s+1]-src.off[s];
        uint32_t J=tgt.off[s+1]-tgt.off[s];
        const uint32_t* sp=&src.tok[src.off[s]];
        const uint32_t* tp=&tgt.tok[tgt.off[s]];
        size_t base=occ_off[s];
        for(uint32_t j=0;j<J;j++){
            uint32_t e=tp[j];
            size_t row=base + (size_t)j*I;
            for(uint32_t i=0;i<I;i++){
                uint32_t f=sp[i];
                uint64_t key=((uint64_t)f<<32)|e;
                bool ins;
                uint32_t pid=pairmap.get_or_insert(key, P, ins);
                if(ins){ pair_f.push_back(f); pair_e.push_back(e); P++; }
                occ[row+i]=pid;
            }
        }
    }
    fprintf(stderr,"[align] unique pairs P=%u t=%.2f\n",P,now_sec()-t0);
    pairmap.keys.clear(); pairmap.keys.shrink_to_fit(); pairmap.vals.clear(); pairmap.vals.shrink_to_fit();
    // build CSR by f and by e
    vector<uint32_t> byf_off(Vs+1,0), bye_off(Vt+1,0);
    for(uint32_t pid=0;pid<P;pid++){ byf_off[pair_f[pid]+1]++; bye_off[pair_e[pid]+1]++; }
    for(uint32_t i=0;i<Vs;i++) byf_off[i+1]+=byf_off[i];
    for(uint32_t i=0;i<Vt;i++) bye_off[i+1]+=bye_off[i];
    vector<uint32_t> byf(P), bye(P);
    vector<uint32_t> curf=byf_off, cure=bye_off;
    for(uint32_t pid=0;pid<P;pid++){ byf[curf[pair_f[pid]]++]=pid; bye[cure[pair_e[pid]]++]=pid; }
    vector<uint32_t>().swap(curf); vector<uint32_t>().swap(cure);
    fprintf(stderr,"[align] CSR built t=%.2f\n",now_sec()-t0);

    PriorCache pc(cfg.lambda, cfg.p_null);

    // train forward: t(en|de)
    vector<float> tF(P, 1.0f/(float)Vt);
    vector<float> tNullF(Vt, 1.0f/(float)Vt);
    vector<double> cntF(P);
    vector<double> nullCntF(Vt);
    vector<float> weights(512);

    for(int it=0; it<cfg.iters; it++){
        double t1=now_sec();
        fill(cntF.begin(), cntF.end(), 0.0);
        fill(nullCntF.begin(), nullCntF.end(), 0.0);
        for(uint32_t s=0;s<N;s++){
            uint32_t I=src.off[s+1]-src.off[s];
            uint32_t J=tgt.off[s+1]-tgt.off[s];
            const float* prior = pc.get_fwd(I,J).data();
            const uint32_t* tp=&tgt.tok[tgt.off[s]];
            size_t base=occ_off[s];
            for(uint32_t j=0;j<J;j++){
                uint32_t e=tp[j];
                const uint32_t* row=&occ[base+(size_t)j*I];
                const float* pr=&prior[(size_t)j*I];
                float wn = (tNullF[e] < 1e-12f ? 1e-12f : tNullF[e]) * cfg.p_null;
                double Z=wn;
                for(uint32_t i=0;i<I;i++){
                    float t=tF[row[i]]; if(t<1e-12f) t=1e-12f;
                    float w=t*pr[i];
                    weights[i]=w;
                    Z+=w;
                }
                if(Z<=0) continue;
                double inv=1.0/Z;
                nullCntF[e] += wn*inv;
                for(uint32_t i=0;i<I;i++){
                    cntF[row[i]] += (double)weights[i]*inv;
                }
            }
        }
        // normalize by f
        for(uint32_t f=0; f<Vs; f++){
            uint32_t a=byf_off[f], b=byf_off[f+1];
            double sum=0;
            for(uint32_t k=a;k<b;k++) sum += cntF[byf[k]];
            if(sum>0){
                float inv=(float)(1.0/sum);
                for(uint32_t k=a;k<b;k++){ uint32_t pid=byf[k]; tF[pid]=(float)cntF[pid]*inv; }
            }
        }
        double sumN=0;
        for(uint32_t e=0;e<Vt;e++) sumN += nullCntF[e];
        if(sumN>0){
            float inv=(float)(1.0/sumN);
            for(uint32_t e=0;e<Vt;e++) tNullF[e]=(float)nullCntF[e]*inv;
        }
        fprintf(stderr,"[align] fwd iter %d done %.2fs\n",it,now_sec()-t1);
    }
    // write forward lexical table
    {
        string path=outprefix+".lex_en_de.bin";
        FILE* f=open_w(path.c_str());
        write_u32(f, Vs); write_u32(f, Vt); write_u32(f, cfg.K);
        vector<pair<float,uint32_t>> tmp;
        for(uint32_t fword=0; fword<Vs; fword++){
            uint32_t a=byf_off[fword], b=byf_off[fword+1];
            tmp.clear();
            for(uint32_t k=a;k<b;k++){ uint32_t pid=byf[k]; tmp.push_back({tF[pid], pair_e[pid]}); }
            if((int)tmp.size() > cfg.K){
                nth_element(tmp.begin(), tmp.begin()+cfg.K, tmp.end(), [](const auto&x,const auto&y){return x.first>y.first;});
                tmp.resize(cfg.K);
            }
            sort(tmp.begin(), tmp.end(), [](const auto&x,const auto&y){return x.first>y.first;});
            uint16_t n=(uint16_t)tmp.size();
            fwrite(&n,2,1,f);
            for(auto &p: tmp){ write_u32(f,p.second); write_f32(f,p.first); }
        }
        // null row probs
        fwrite(tNullF.data(),4,Vt,f);
        fclose(f);
    }
    // Viterbi forward alignments
    vector<vector<pair<uint16_t,uint16_t>>> fwd_al(N);
    for(uint32_t s=0;s<N;s++){
        uint32_t I=src.off[s+1]-src.off[s];
        uint32_t J=tgt.off[s+1]-tgt.off[s];
        const float* prior=pc.get_fwd(I,J).data();
        const uint32_t* tp=&tgt.tok[tgt.off[s]];
        size_t base=occ_off[s];
        auto &al=fwd_al[s];
        for(uint32_t j=0;j<J;j++){
            uint32_t e=tp[j];
            const uint32_t* row=&occ[base+(size_t)j*I];
            const float* pr=&prior[(size_t)j*I];
            float wn=(tNullF[e]<1e-12f?1e-12f:tNullF[e])*cfg.p_null;
            float best=wn; int besti=-1;
            for(uint32_t i=0;i<I;i++){
                float t=tF[row[i]]; if(t<1e-12f) t=1e-12f;
                float w=t*pr[i];
                if(w>best){ best=w; besti=(int)i; }
            }
            if(besti>=0) al.push_back({(uint16_t)besti,(uint16_t)j});
        }
    }
    fprintf(stderr,"[align] forward done t=%.2f\n",now_sec()-t0);
    // free forward tables
    vector<float>().swap(tF); vector<double>().swap(cntF); vector<float>().swap(tNullF); vector<double>().swap(nullCntF);

    // train backward: t(de|en)
    vector<float> tB(P, 1.0f/(float)Vs);
    vector<float> tNullB(Vs, 1.0f/(float)Vs);
    vector<double> cntB(P);
    vector<double> nullCntB(Vs);
    for(int it=0; it<cfg.iters; it++){
        double t1=now_sec();
        fill(cntB.begin(), cntB.end(), 0.0);
        fill(nullCntB.begin(), nullCntB.end(), 0.0);
        for(uint32_t s=0;s<N;s++){
            uint32_t I=src.off[s+1]-src.off[s];
            uint32_t J=tgt.off[s+1]-tgt.off[s];
            const float* prior=pc.get_bwd(I,J).data();
            const uint32_t* sp=&src.tok[src.off[s]];
            size_t base=occ_off[s];
            for(uint32_t i=0;i<I;i++){
                uint32_t f=sp[i];
                const float* pr=&prior[(size_t)i*J];
                float wn=(tNullB[f]<1e-12f?1e-12f:tNullB[f])*cfg.p_null;
                double Z=wn;
                for(uint32_t j=0;j<J;j++){
                    uint32_t pid=occ[base+(size_t)j*I+i];
                    float t=tB[pid]; if(t<1e-12f) t=1e-12f;
                    float w=t*pr[j];
                    weights[j]=w; Z+=w;
                }
                if(Z<=0) continue;
                double inv=1.0/Z;
                nullCntB[f] += wn*inv;
                for(uint32_t j=0;j<J;j++){
                    uint32_t pid=occ[base+(size_t)j*I+i];
                    cntB[pid] += (double)weights[j]*inv;
                }
            }
        }
        for(uint32_t e=0;e<Vt;e++){
            uint32_t a=bye_off[e], b=bye_off[e+1];
            double sum=0;
            for(uint32_t k=a;k<b;k++) sum += cntB[bye[k]];
            if(sum>0){
                float inv=(float)(1.0/sum);
                for(uint32_t k=a;k<b;k++){ uint32_t pid=bye[k]; tB[pid]=(float)cntB[pid]*inv; }
            }
        }
        double sumN=0;
        for(uint32_t f=0;f<Vs;f++) sumN += nullCntB[f];
        if(sumN>0){
            float inv=(float)(1.0/sumN);
            for(uint32_t f=0;f<Vs;f++) tNullB[f]=(float)nullCntB[f]*inv;
        }
        fprintf(stderr,"[align] bwd iter %d done %.2fs\n",it,now_sec()-t1);
    }
    // write backward lexical table
    {
        string path=outprefix+".lex_de_en.bin";
        FILE* f=open_w(path.c_str());
        write_u32(f, Vt); write_u32(f, Vs); write_u32(f, cfg.K);
        vector<pair<float,uint32_t>> tmp;
        for(uint32_t eword=0; eword<Vt; eword++){
            uint32_t a=bye_off[eword], b=bye_off[eword+1];
            tmp.clear();
            for(uint32_t k=a;k<b;k++){ uint32_t pid=bye[k]; tmp.push_back({tB[pid], pair_f[pid]}); }
            if((int)tmp.size() > cfg.K){
                nth_element(tmp.begin(), tmp.begin()+cfg.K, tmp.end(), [](const auto&x,const auto&y){return x.first>y.first;});
                tmp.resize(cfg.K);
            }
            sort(tmp.begin(), tmp.end(), [](const auto&x,const auto&y){return x.first>y.first;});
            uint16_t n=(uint16_t)tmp.size();
            fwrite(&n,2,1,f);
            for(auto &p: tmp){ write_u32(f,p.second); write_f32(f,p.first); }
        }
        fwrite(tNullB.data(),4,Vs,f);
        fclose(f);
    }
    // Viterbi backward alignments: output pairs (de_pos, en_pos) = (j, i)
    vector<vector<pair<uint16_t,uint16_t>>> bwd_al(N);
    for(uint32_t s=0;s<N;s++){
        uint32_t I=src.off[s+1]-src.off[s];
        uint32_t J=tgt.off[s+1]-tgt.off[s];
        const float* prior=pc.get_bwd(I,J).data();
        const uint32_t* sp=&src.tok[src.off[s]];
        size_t base=occ_off[s];
        auto &al=bwd_al[s];
        for(uint32_t i=0;i<I;i++){
            uint32_t f=sp[i];
            const float* pr=&prior[(size_t)i*J];
            float wn=(tNullB[f]<1e-12f?1e-12f:tNullB[f])*cfg.p_null;
            float best=wn; int bestj=-1;
            for(uint32_t j=0;j<J;j++){
                uint32_t pid=occ[base+(size_t)j*I+i];
                float t=tB[pid]; if(t<1e-12f) t=1e-12f;
                float w=t*pr[j];
                if(w>best){ best=w; bestj=(int)j; }
            }
            if(bestj>=0) al.push_back({(uint16_t)i,(uint16_t)bestj});
        }
    }
    // write alignment files
    auto write_al=[&](const string& path, vector<vector<pair<uint16_t,uint16_t>>> &al){
        FILE* f=open_w(path.c_str());
        write_u32(f,N);
        for(uint32_t s=0;s<N;s++){
            uint32_t cnt=al[s].size();
            write_u32(f,cnt);
            for(auto &p: al[s]){
                uint16_t a=p.first,b=p.second;
                fwrite(&a,2,1,f); fwrite(&b,2,1,f);
            }
        }
        fclose(f);
    };
    write_al(outprefix+".fwd.align", fwd_al);
    write_al(outprefix+".bwd.align", bwd_al);
    fprintf(stderr,"[align] all done t=%.2f\n",now_sec()-t0);
    return 0;
}
