#pragma once
#include "aligner.hpp"
#include "lm.hpp"
#include "vocab.hpp"
#include <cstdint>
#include <unordered_map>
#include <vector>

// 4-gram Modified Kneser-Ney Bilingual Tuple Language Model (Marino et al. 2006)
// Models target sequence of aligned minimal bilingual units b_i = (primary_f(e_i), e_i).
struct BilingualTupleModel {
    static constexpr uint32_t BI_NULL = 0;
    static constexpr uint32_t BI_BOS  = 1;
    static constexpr uint32_t BI_EOS  = 2;
    static constexpr uint32_t BI_UNK  = 3;

    std::unordered_map<uint64_t, uint32_t> pair2id;
    uint32_t num_tuples = 4;
    NgramLM lm;

    static inline uint64_t pack_pair(uint32_t f, uint32_t e) {
        return (static_cast<uint64_t>(f) << 32) | static_cast<uint64_t>(e);
    }

    uint32_t lookup_pair(uint32_t f, uint32_t e) const {
        auto it = pair2id.find(pack_pair(f, e));
        return (it != pair2id.end()) ? it->second : BI_UNK;
    }

    uint32_t get_or_add_pair(uint32_t f, uint32_t e) {
        uint64_t key = pack_pair(f, e);
        auto it = pair2id.find(key);
        if (it != pair2id.end()) return it->second;
        uint32_t id = num_tuples++;
        pair2id.emplace(key, id);
        return id;
    }

    void fit(const std::vector<std::vector<uint32_t>>& sents_de,
             const std::vector<std::vector<uint32_t>>& sents_en,
             const std::vector<SymAlignment>& aligns,
             const WordAligner& aligner,
             int order = 4)
    {
        const size_t N = sents_en.size();
        pair2id.clear();
        pair2id.reserve(600000);
        num_tuples = 4;

        std::vector<std::vector<uint32_t>> bi_corpus;
        bi_corpus.reserve(N);

        std::vector<uint32_t> best_f;
        std::vector<float> best_aff;

        for (size_t s = 0; s < N; ++s) {
            const auto& f_sent = sents_de[s];
            const auto& e_sent = sents_en[s];
            const size_t J = f_sent.size();
            const size_t I = e_sent.size();
            if (I == 0) continue;

            best_f.assign(I, Vocab::ID_NULL);
            best_aff.assign(I, -1.0f);

            for (auto [j, i] : aligns[s].links) {
                if (j < J && i < I) {
                    uint32_t fw = f_sent[j];
                    uint32_t ew = e_sent[i];
                    float aff = aligner.get_prob_ef(ew, fw) * aligner.get_prob_fe(ew, fw);
                    if (aff > best_aff[i]) {
                        best_aff[i] = aff;
                        best_f[i] = fw;
                    }
                }
            }

            std::vector<uint32_t> bsent(I);
            for (size_t i = 0; i < I; ++i) {
                bsent[i] = get_or_add_pair(best_f[i], e_sent[i]);
            }
            bi_corpus.push_back(std::move(bsent));
        }

        lm.fit(bi_corpus, num_tuples, order, BI_BOS, BI_EOS, BI_UNK, 2);
    }
};
