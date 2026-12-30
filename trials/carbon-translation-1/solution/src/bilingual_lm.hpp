#pragma once
#include "common.hpp"
#include "aligner.hpp"
#include "lm.hpp"
#include "word_classes.hpp"

namespace smt {

// Bilingual 4-gram Lexical LM (Niehues et al. 2011) +
// 6-gram Bilingual Word-Class & Jump-Operation Sequence LM (Durrani et al. 2011 OSM / Marino et al. 2006)
class BilingualModelSuite {
public:
    int C_src = 64;
    int C_tgt = 80;
    WordId next_bi_id = 5;
    FlatMap<WordId> bi_pair_map; // ((uint64_t(e) << 32) | f) -> bi_id

    ModifiedKneserNeyLM<7> bi_lex_lm;  // 4-gram over (e_j, f_{a(j)})
    ModifiedKneserNeyLM<7> osm_cls_lm; // 6-gram over (cls(e_j), cls(f_{a(j)}), jump_bucket)

    static inline int osm_jump_bucket(int cur_src_pos, int prev_src_pos) {
        if (cur_src_pos < 0) return 0; // unaligned target insertion
        int d = cur_src_pos - prev_src_pos;
        if (d == 0) return 1;  // fertility / same source token
        if (d == 1) return 2;  // monotone +1
        if (d == -1) return 3; // adjacent swap -1
        if (d > 1) return 4;   // forward jump over gap
        return 5;              // backward jump into gap
    }

    inline WordId pack_osm(int tc, int sc, int jb) const {
        int tc_c = std::clamp(tc, 0, C_tgt - 1);
        int sc_c = std::clamp(sc, 0, C_src - 1);
        int jb_c = std::clamp(jb, 0, 5);
        return static_cast<WordId>(5 + (tc_c * C_src + sc_c) * 6 + jb_c);
    }

    inline WordId lookup_bi(WordId e, WordId f) const {
        uint64_t key = (static_cast<uint64_t>(e) << 32) | static_cast<uint64_t>(f);
        const WordId* p = bi_pair_map.find(key);
        return p ? *p : UNK_ID;
    }

    inline WordId get_or_add_bi(WordId e, WordId f) {
        uint64_t key = (static_cast<uint64_t>(e) << 32) | static_cast<uint64_t>(f);
        if (WordId* p = bi_pair_map.find(key)) return *p;
        WordId id = next_bi_id++;
        bi_pair_map.insert(key, id);
        return id;
    }

    void fit(const std::vector<std::vector<WordId>>& train_src,
             const std::vector<std::vector<WordId>>& train_tgt,
             const std::vector<SentAlignment>& alignments,
             const SparseLexTable& lex_ef,
             const WordClusterer& src_cls,
             const WordClusterer& tgt_cls) {
        auto t0 = std::chrono::steady_clock::now();
        C_src = src_cls.num_classes;
        C_tgt = tgt_cls.num_classes;
        next_bi_id = 5;
        bi_pair_map.clear();
        bi_pair_map.reserve(524288);

        size_t N = train_src.size();
        std::vector<std::vector<WordId>> bi_corpus(N);
        std::vector<std::vector<WordId>> osm_corpus(N);

        std::vector<std::vector<int>> t2s;
        for (size_t s = 0; s < N; ++s) {
            const auto& F = train_src[s];
            const auto& E = train_tgt[s];
            const auto& A = alignments[s];
            int I = static_cast<int>(F.size());
            int J = static_cast<int>(E.size());
            if (J == 0) continue;

            t2s.assign(J, {});
            for (const auto& [i, j] : A) {
                if (i < I && j < J) t2s[j].push_back(i);
            }

            bi_corpus[s].resize(J);
            osm_corpus[s].resize(J);
            int prev_src = -1;

            for (int j = 0; j < J; ++j) {
                WordId ej = E[j];
                WordId fj = EPS_ID;
                int cur_src = -1;
                if (!t2s[j].empty()) {
                    best_src_for_tgt(F, ej, t2s[j], lex_ef, cur_src, fj);
                }
                int jb = osm_jump_bucket(cur_src, prev_src);
                if (cur_src >= 0) prev_src = cur_src;

                bi_corpus[s][j] = get_or_add_bi(ej, fj);
                osm_corpus[s][j] = pack_osm(tgt_cls.cls(ej), src_cls.cls(fj), jb);
            }
        }

        size_t osm_vocab_sz = static_cast<size_t>(5 + C_tgt * C_src * 6);
        #pragma omp parallel sections
        {
            #pragma omp section
            { bi_lex_lm.fit(bi_corpus, static_cast<size_t>(next_bi_id), 4); }
            #pragma omp section
            { osm_cls_lm.fit(osm_corpus, osm_vocab_sz, 6); }
        }

        std::cerr << "[BilingualLM] Fit 4-gram BiLex LM (" << (next_bi_id - 5)
                  << " bi-types) & 6-gram OSM-Class LM in " << elapsed_sec(t0) << "s\n";
    }

    static inline void best_src_for_tgt(const std::vector<WordId>& F,
                                        WordId ej,
                                        const std::vector<int>& aligned_is,
                                        const SparseLexTable& lex_ef,
                                        int& out_pos,
                                        WordId& out_fid) {
        out_pos = aligned_is[0];
        out_fid = F[out_pos];
        if (aligned_is.size() == 1) return;
        float best_p = lex_ef.get_prob(out_fid, ej);
        for (size_t k = 1; k < aligned_is.size(); ++k) {
            int pos = aligned_is[k];
            float p = lex_ef.get_prob(F[pos], ej);
            if (p > best_p) {
                best_p = p;
                out_pos = pos;
                out_fid = F[pos];
            }
        }
    }
};

} // namespace smt
