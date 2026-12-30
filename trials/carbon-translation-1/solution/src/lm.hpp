#pragma once
#include "common.hpp"

namespace smt {

template <int MAX_ORDER = 7>
struct LMState {
    std::array<WordId, MAX_ORDER - 1> ctx{};
    uint8_t len = 0;

    bool operator==(const LMState& o) const {
        if (len != o.len) return false;
        for (uint8_t i = 0; i < len; ++i) {
            if (ctx[i] != o.ctx[i]) return false;
        }
        return true;
    }

    uint64_t hash() const {
        uint64_t h = mix64(0x243f6a8885a308d3ULL ^ len);
        for (uint8_t i = 0; i < len; ++i) {
            h = mix64(h ^ (static_cast<uint64_t>(ctx[i]) + 0x9e3779b97f4a7c15ULL));
        }
        return h == 0 ? 1ULL : h;
    }
};

// Exact Interpolated Modified Kneser-Ney Language Model (Chen & Goodman 1998)
// with KenLM/SRILM BOS-pinned true-count handling and lossless right-state minimization.
template <int MAX_ORDER = 7>
class ModifiedKneserNeyLM {
public:
    using State = LMState<MAX_ORDER>;

    int order = 5;
    float unk_log10_prob = -6.0f;

    static inline uint64_t hash_ngram(const WordId* w, int len) {
        uint64_t h = mix64(0x6a09e667f3bcc908ULL ^ static_cast<uint64_t>(len));
        for (int i = 0; i < len; ++i) {
            h = mix64(h ^ (static_cast<uint64_t>(w[i]) + 0x9e3779b97f4a7c15ULL));
        }
        return h == 0 ? 1ULL : h;
    }

    void fit(const std::vector<std::vector<WordId>>& corpus, size_t vocab_size, int lm_order) {
        auto t0 = std::chrono::steady_clock::now();
        order = std::min(lm_order, MAX_ORDER);

        struct NgramRec {
            uint32_t offset;
            uint32_t true_cnt;
            uint32_t cont_cnt;
        };

        std::vector<WordId> arena;
        arena.reserve(corpus.size() * 25 * 2);
        std::vector<FlatMap<uint32_t>> ng_idx(order + 1);
        std::vector<std::vector<NgramRec>> recs(order + 1);

        for (int n = 1; n <= order; ++n) {
            size_t est = (n == 1) ? vocab_size : std::min<size_t>(4500000, corpus.size() * 18);
            ng_idx[n].reserve(est);
            recs[n].reserve(est);
        }

        std::vector<WordId> padded;
        padded.reserve(256);

        for (const auto& sent : corpus) {
            padded.assign(order - 1, BOS_ID);
            padded.insert(padded.end(), sent.begin(), sent.end());
            padded.push_back(EOS_ID);

            int L = static_cast<int>(padded.size());
            for (int i = order - 1; i < L; ++i) {
                for (int n = 1; n <= order; ++n) {
                    const WordId* ptr = &padded[i - n + 1];
                    uint64_t h = hash_ngram(ptr, n);
                    uint32_t* p = ng_idx[n].find(h);
                    if (p) {
                        recs[n][*p].true_cnt += 1;
                    } else {
                        uint32_t id = static_cast<uint32_t>(recs[n].size());
                        uint32_t off = static_cast<uint32_t>(arena.size());
                        arena.insert(arena.end(), ptr, ptr + n);
                        recs[n].push_back({off, 1, 0});
                        ng_idx[n].insert(h, id);
                    }
                }
            }
        }

        for (int n = 2; n <= order; ++n) {
            for (const auto& r : recs[n]) {
                const WordId* suffix_ptr = &arena[r.offset + 1];
                uint64_t sh = hash_ngram(suffix_ptr, n - 1);
                uint32_t* sp = ng_idx[n - 1].find(sh);
                if (sp) {
                    recs[n - 1][*sp].cont_cnt += 1;
                }
            }
        }

        struct Discounts {
            double d1 = 0.5, d2 = 1.0, d3 = 1.25;
            double get(uint32_t c) const {
                if (c == 0) return 0.0;
                if (c == 1) return d1;
                if (c == 2) return d2;
                return d3;
            }
        };

        auto estimate_disc = [](uint64_t c1, uint64_t c2, uint64_t c3, uint64_t c4) {
            Discounts d;
            if (c1 > 0 && c2 > 0 && c3 > 0 && c4 > 0) {
                double Y = static_cast<double>(c1) / (static_cast<double>(c1) + 2.0 * static_cast<double>(c2));
                d.d1 = std::clamp(1.0 - 2.0 * Y * (static_cast<double>(c2) / c1), 0.05, 0.98);
                d.d2 = std::clamp(2.0 - 3.0 * Y * (static_cast<double>(c3) / c2), 0.10, 1.95);
                d.d3 = std::clamp(3.0 - 4.0 * Y * (static_cast<double>(c4) / c3), 0.20, 2.90);
            }
            return d;
        };

        std::vector<Discounts> disc_cont(order + 1), disc_true(order + 1);
        for (int n = 1; n <= order; ++n) {
            uint64_t k1 = 0, k2 = 0, k3 = 0, k4 = 0;
            uint64_t t1 = 0, t2 = 0, t3 = 0, t4 = 0;
            for (const auto& r : recs[n]) {
                bool bos_pinned = (arena[r.offset] == BOS_ID);
                if (!bos_pinned) {
                    uint32_t v = (n == order) ? r.true_cnt : std::max(1U, r.cont_cnt);
                    if (v == 1) ++k1;
                    else if (v == 2) ++k2;
                    else if (v == 3) ++k3;
                    else if (v == 4) ++k4;
                }
                uint32_t tv = r.true_cnt;
                if (tv == 1) ++t1;
                else if (tv == 2) ++t2;
                else if (tv == 3) ++t3;
                else if (tv == 4) ++t4;
            }
            disc_true[n] = estimate_disc(t1, t2, t3, t4);
            disc_cont[n] = (n == order) ? disc_true[n] : estimate_disc(k1, k2, k3, k4);
        }

        auto eff_val = [&](int n, const NgramRec& r) -> uint32_t {
            bool bos_pinned = (arena[r.offset] == BOS_ID);
            return (n == order || bos_pinned) ? r.true_cnt : std::max(1U, r.cont_cnt);
        };
        auto eff_disc = [&](int n, const NgramRec& r, uint32_t v) -> double {
            bool bos_pinned = (arena[r.offset] == BOS_ID);
            return (n == order || bos_pinned) ? disc_true[n].get(v) : disc_cont[n].get(v);
        };

        struct CtxStat {
            uint64_t sum_val = 0;
            double disc_mass = 0.0;
            double gamma = 1.0;
        };

        size_t total_ngrams = 0;
        size_t total_ctxs = 0;
        for (int n = 1; n <= order; ++n) total_ngrams += recs[n].size();
        for (int n = 2; n <= order; ++n) total_ctxs += recs[n - 1].size() + 16;

        ngram_log10_prob_.clear();
        ctx_log10_bow_.clear();
        ngram_log10_prob_.reserve(total_ngrams + 16);
        ctx_log10_bow_.reserve(total_ctxs + 16);

        // Order 1 (unigrams never start with BOS_ID since BOS is not predicted)
        uint64_t uni_sum = 0;
        double uni_disc_mass = 0.0;
        for (const auto& r : recs[1]) {
            uint32_t v = eff_val(1, r);
            uni_sum += v;
            uni_disc_mass += eff_disc(1, r, v);
        }
        double V_eff = static_cast<double>(std::max<size_t>(vocab_size, recs[1].size() + 1));
        double gamma0 = std::clamp(uni_disc_mass / std::max(1.0, static_cast<double>(uni_sum)), 1e-9, 0.999999);
        double p_zerogram = gamma0 / V_eff;
        unk_log10_prob = static_cast<float>(std::log10(std::max(1e-12, p_zerogram)));

        for (const auto& r : recs[1]) {
            WordId w = arena[r.offset];
            uint32_t v = eff_val(1, r);
            double d = eff_disc(1, r, v);
            double p = std::max(0.0, static_cast<double>(v) - d) /
                           std::max(1.0, static_cast<double>(uni_sum)) +
                       p_zerogram;
            ngram_log10_prob_.insert(hash_ngram(&w, 1), static_cast<float>(std::log10(std::max(1e-12, p))));
        }

        // Orders n = 2 .. order
        FlatMap<CtxStat> ctx_stats;
        for (int n = 2; n <= order; ++n) {
            ctx_stats.clear();
            ctx_stats.reserve(recs[n].size() / 2 + 64);

            for (const auto& r : recs[n]) {
                uint32_t v = eff_val(n, r);
                double d = eff_disc(n, r, v);
                uint64_t ch = hash_ngram(&arena[r.offset], n - 1);
                CtxStat& cs = ctx_stats[ch];
                cs.sum_val += v;
                cs.disc_mass += d;
            }

            ctx_stats.for_each_mut([&](uint64_t ch, CtxStat& cs) {
                cs.gamma = std::clamp(cs.disc_mass / std::max(1.0, static_cast<double>(cs.sum_val)), 1e-9, 0.999999);
                ctx_log10_bow_.insert(ch, static_cast<float>(std::log10(cs.gamma)));
            });

            for (const auto& r : recs[n]) {
                const WordId* ptr = &arena[r.offset];
                uint32_t v = eff_val(n, r);
                double d = eff_disc(n, r, v);
                uint64_t ch = hash_ngram(ptr, n - 1);
                const CtxStat* cs = ctx_stats.find(ch);
                double p_lower = std::pow(10.0, static_cast<double>(query_raw(ptr + 1, n - 1)));
                double p = std::max(0.0, static_cast<double>(v) - d) /
                               std::max(1.0, static_cast<double>(cs->sum_val)) +
                           cs->gamma * p_lower;
                uint64_t nh = hash_ngram(ptr, n);
                ngram_log10_prob_.insert(nh, static_cast<float>(std::log10(std::max(1e-12, p))));
            }
        }

        std::cerr << "[MKN-LM] Trained " << order << "-gram LM ("
                  << ngram_log10_prob_.size() << " n-grams, "
                  << ctx_log10_bow_.size() << " contexts) in " << elapsed_sec(t0) << "s\n";
    }

    State initial_state() const {
        State st;
        int k = order - 1;
        st.len = static_cast<uint8_t>(k);
        for (int i = 0; i < k; ++i) st.ctx[i] = BOS_ID;
        minimize_state(st);
        return st;
    }

    inline float score_and_step(const State& st, WordId w, State& next_st) const {
        WordId buf[MAX_ORDER];
        for (uint8_t i = 0; i < st.len; ++i) buf[i] = st.ctx[i];
        buf[st.len] = w;
        int total_len = static_cast<int>(st.len) + 1;

        float lp = query_raw(buf, total_len);

        int keep = std::min(total_len, order - 1);
        int start = total_len - keep;
        next_st.len = static_cast<uint8_t>(keep);
        for (int i = 0; i < keep; ++i) next_st.ctx[i] = buf[start + i];
        minimize_state(next_st);
        return lp;
    }

    inline float score_only(const State& st, WordId w) const {
        WordId buf[MAX_ORDER];
        for (uint8_t i = 0; i < st.len; ++i) buf[i] = st.ctx[i];
        buf[st.len] = w;
        return query_raw(buf, static_cast<int>(st.len) + 1);
    }

    inline float query_raw(const WordId* buf, int len) const {
        float bow_sum = 0.0f;
        for (int start = 0; start < len; ++start) {
            int cur_n = len - start;
            uint64_t nh = hash_ngram(buf + start, cur_n);
            if (const float* p = ngram_log10_prob_.find(nh)) {
                return bow_sum + (*p);
            }
            if (cur_n > 1) {
                uint64_t ch = hash_ngram(buf + start, cur_n - 1);
                if (const float* b = ctx_log10_bow_.find(ch)) {
                    bow_sum += (*b);
                }
            }
        }
        return bow_sum + unk_log10_prob;
    }

private:
    inline void minimize_state(State& st) const {
        while (st.len > 0) {
            uint64_t ch = hash_ngram(st.ctx.data(), st.len);
            if (ctx_log10_bow_.find(ch) != nullptr) break;
            for (uint8_t i = 1; i < st.len; ++i) st.ctx[i - 1] = st.ctx[i];
            st.len--;
        }
    }

    FlatMap<float> ngram_log10_prob_;
    FlatMap<float> ctx_log10_bow_;
};

} // namespace smt
