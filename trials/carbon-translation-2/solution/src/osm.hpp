#pragma once
#include "aligner.hpp"
#include "lm.hpp"
#include "vocab.hpp"
#include "word_classes.hpp"
#include <algorithm>
#include <cstdint>
#include <vector>

// 5-gram Modified Kneser-Ney Operation Sequence / Bilingual Class-Jump Model (Durrani et al. 2011/2013 inspired).
// Models target-ordered sequence of joint translation + reordering operations:
//   op_tok = pack(cls_de(f_aligned), cls_en(e_i), jump_bucket(curr_j - prev_j))
// Zero gradients; pure empirical 5-gram Modified Kneser-Ney count smoothing.
struct OperationSequenceModel {
    static constexpr uint32_t OP_NULL = 0;
    static constexpr uint32_t OP_BOS  = 1;
    static constexpr uint32_t OP_EOS  = 2;
    static constexpr uint32_t OP_UNK  = 3;
    static constexpr uint32_t NUM_JUMP_BUCKETS = 9;
    static constexpr uint32_t OP_OFFSET = 4;

    uint32_t C_de = 1;
    uint32_t C_en = 1;
    uint32_t vocab_size = 4;
    NgramLM lm;

    // 9 jump buckets for German-to-English local & clause-level reordering:
    // 0: NULL-aligned target word (target insertion)
    // 1: delta == 0        (same source word, 1-to-many / compound expansion)
    // 2: delta == +1       (monotone step)
    // 3: delta in [+2, +3] (short forward skip)
    // 4: delta in [+4, +7] (medium forward verb/clause fronting)
    // 5: delta >= +8       (long-range clause-final German verb fronting)
    // 6: delta == -1       (adjacent swap)
    // 7: delta in [-7, -2] (medium backward return to middle field)
    // 8: delta <= -8       (long-range backward return to middle field)
    static inline uint32_t jump_bucket(int curr_j, int prev_j) {
        if (curr_j < 0) return 0;
        int d = curr_j - prev_j;
        if (d == 0) return 1;
        if (d == 1) return 2;
        if (d >= 2 && d <= 3) return 3;
        if (d >= 4 && d <= 7) return 4;
        if (d >= 8) return 5;
        if (d == -1) return 6;
        if (d >= -7) return 7;
        return 8;
    }

    inline uint32_t pack_op(uint32_t c_de, uint32_t c_en, uint32_t jb) const {
        if (c_de >= C_de) c_de = 0;
        if (c_en >= C_en) c_en = C_en - 1;
        return OP_OFFSET + ((c_de * C_en + c_en) * NUM_JUMP_BUCKETS + jb);
    }

    void fit(const std::vector<std::vector<uint32_t>>& sents_de,
             const std::vector<std::vector<uint32_t>>& sents_en,
             const std::vector<SymAlignment>& aligns,
             const WordAligner& aligner,
             const WordClusterer& cls_de,
             const WordClusterer& cls_en,
             int order = 5)
    {
        C_de = cls_de.total_classes();
        C_en = cls_en.total_classes();
        vocab_size = OP_OFFSET + C_de * C_en * NUM_JUMP_BUCKETS;

        const size_t N = sents_en.size();
        std::vector<std::vector<uint32_t>> op_corpus;
        op_corpus.reserve(N);

        std::vector<int> best_j;
        std::vector<float> best_aff;

        for (size_t s = 0; s < N; ++s) {
            const auto& f_sent = sents_de[s];
            const auto& e_sent = sents_en[s];
            const size_t J = f_sent.size();
            const size_t I = e_sent.size();
            if (I == 0) continue;

            best_j.assign(I, -1);
            best_aff.assign(I, -1.0f);

            for (auto [j, i] : aligns[s].links) {
                if (j < J && i < I) {
                    float aff = aligner.get_prob_ef(e_sent[i], f_sent[j]) * aligner.get_prob_fe(e_sent[i], f_sent[j]);
                    if (aff > best_aff[i]) {
                        best_aff[i] = aff;
                        best_j[i] = static_cast<int>(j);
                    }
                }
            }

            std::vector<uint32_t> ops;
            ops.reserve(I + 1);
            int prev_j = -1; // before BOS, prev_j = -1 so j = 0 has delta = +1 (Monotone)
            for (size_t i = 0; i < I; ++i) {
                int cj = best_j[i];
                uint32_t c_f = (cj >= 0) ? cls_de.word2class[f_sent[cj]] : WordClusterer::CLS_NULL;
                uint32_t c_e = cls_en.word2class[e_sent[i]];
                uint32_t jb  = jump_bucket(cj, prev_j);
                ops.push_back(pack_op(c_f, c_e, jb));
                if (cj >= 0) prev_j = cj;
            }
            // Final sentence-closing jump into virtual source EOS at position J
            ops.push_back(pack_op(WordClusterer::CLS_EOS, WordClusterer::CLS_EOS,
                                  jump_bucket(static_cast<int>(J), prev_j)));
            op_corpus.push_back(std::move(ops));
        }

        lm.fit(op_corpus, vocab_size, order, OP_BOS, OP_EOS, OP_UNK, 2);
    }
};
