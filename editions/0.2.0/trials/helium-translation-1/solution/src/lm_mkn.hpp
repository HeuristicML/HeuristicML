#pragma once
#include "common.hpp"

namespace smt {

static constexpr int MAX_LM_ORDER = 10;

// Runtime compact LM node for intermediate orders (1..order-1)
struct LMNode {
    uint32_t id = 0;   // node ID used as suffix parent in order k+1
    float log_p = 0.0f;
    float log_bo = 1.0f;  // >0.5 sentinel means "no observed extensions (not a valid context)"
};

// Runtime leaf LM entry for max_order (no id, no log_bo needed!)
struct LMLeaf {
    float log_p = 0.0f;
};

struct LMState {
    uint32_t words[MAX_LM_ORDER - 1] = {};
    uint8_t len = 0;

    bool operator==(const LMState& o) const {
        if (len != o.len) return false;
        for (uint8_t i = 0; i < len; ++i) {
            if (words[i] != o.words[i]) return false;
        }
        return true;
    }

    uint64_t hash() const {
        uint64_t h = 0x9e3779b97f4a7c15ULL ^ len;
        for (uint8_t i = 0; i < len; ++i) {
            h = splitmix64(h * 1000003ULL + words[i] + 31ULL);
        }
        return h;
    }
};

struct MKNLM {
    int order = 5;
    Vocab vocab;
    // Order 1 indexed directly by word_id (0..V-1)
    std::vector<LMNode> unigrams;
    // Orders 2..order-1: key = (uint64_t(suffix_node_id) << 32) | uint64_t(oldest_word_id)
    // Wait: suffix_node_id is in table[k-1], representing (w_{t-k+2}..w_t), oldest_word is w_{t-k+1}
    std::vector<U64Map<LMNode>> mid;   // index 0..order-3 corresponds to order 2..order-1
    // Order == order (when order >= 2)
    U64Map<LMLeaf> top;

    static inline uint64_t make_key(uint32_t suffix_id, uint32_t oldest_w) {
        return (static_cast<uint64_t>(suffix_id) << 32) | static_cast<uint64_t>(oldest_w);
    }

    inline uint32_t word_id(const std::string& w) const {
        return vocab.get(w);
    }

    // Lookup log_bo for context ctx[0..clen-1] (oldest to newest), where 1 <= clen <= order-1.
    // Returns 0.0f if context has no extensions (backoff factor = 1.0), else log(gamma(ctx)) <= 0.
    // Also sets out_valid=true iff context has observed extensions.
    inline float get_bo(const uint32_t* ctx, int clen, bool& out_valid) const {
        if (clen <= 0) { out_valid = true; return 0.0f; }
        uint32_t wid = ctx[clen - 1];
        if (wid >= unigrams.size()) { out_valid = false; return 0.0f; }
        const LMNode* cur = &unigrams[wid];
        for (int k = 2; k <= clen; ++k) {
            if (k >= order) { out_valid = false; return 0.0f; }
            uint32_t oldest = ctx[clen - k];
            cur = mid[k - 2].find(make_key(cur->id, oldest));
            if (!cur) { out_valid = false; return 0.0f; }
        }
        if (cur->log_bo > 0.5f) {
            out_valid = false;
            return 0.0f;
        }
        out_valid = true;
        return cur->log_bo;
    }

    // Score P(w | ctx[0..clen-1]) in natural log (ln)
    // ctx is oldest to newest, clen <= order - 1
    inline float score_raw(const uint32_t* ctx, int clen, uint32_t w) const {
        if (w >= unigrams.size()) w = Vocab::UNK;
        if (w == Vocab::BOS) return -20.0f;
        const LMNode* uni = &unigrams[w];
        float best_lp = uni->log_p;
        int matched = 1;
        uint32_t cur_id = uni->id;
        int max_try = std::min(clen + 1, order);

        for (int k = 2; k <= max_try; ++k) {
            uint32_t oldest = ctx[clen - k + 1];
            uint64_t key = make_key(cur_id, oldest);
            if (k < order) {
                const LMNode* nd = mid[k - 2].find(key);
                if (!nd) break;
                best_lp = nd->log_p;
                cur_id = nd->id;
                matched = k;
            } else {
                const LMLeaf* lf = top.find(key);
                if (!lf) break;
                best_lp = lf->log_p;
                matched = k;
            }
        }
        if (matched == max_try) return best_lp;

        // Add backoff weights for contexts of length [matched .. clen]
        // Context of length L is ctx[clen - L .. clen - 1]
        if (clen <= 0) return best_lp;
        uint32_t wid = ctx[clen - 1];
        if (wid >= unigrams.size()) return best_lp;
        const LMNode* hnode = &unigrams[wid];
        if (matched <= 1 && hnode->log_bo <= 0.5f) {
            best_lp += hnode->log_bo;
        }
        for (int L = 2; L <= clen; ++L) {
            if (L >= order) break;
            hnode = mid[L - 2].find(make_key(hnode->id, ctx[clen - L]));
            if (!hnode) break;
            if (L >= matched && hnode->log_bo <= 0.5f) {
                best_lp += hnode->log_bo;
            }
        }
        return best_lp;
    }

    // Score P(w | st) and advance state with exact backoff state minimization
    inline float score_step(const LMState& st, uint32_t w, LMState& out_st) const {
        if (w >= unigrams.size()) w = Vocab::UNK;
        float lp = score_raw(st.words, st.len, w);
        // Build new raw context: suffix of (st.words..., w) up to order - 1
        int max_c = order - 1;
        uint32_t tmp[MAX_LM_ORDER];
        int n = 0;
        int start = (st.len + 1 > max_c) ? (st.len + 1 - max_c) : 0;
        for (int i = start; i < st.len; ++i) tmp[n++] = st.words[i];
        tmp[n++] = w;
        // Trim to longest suffix that is a valid context (has observed extensions!)
        int keep = 0;
        if (n >= 1 && tmp[n - 1] < unigrams.size()) {
            const LMNode* h = &unigrams[tmp[n - 1]];
            if (h->log_bo <= 0.5f) keep = 1;
            for (int L = 2; L <= n && L < order; ++L) {
                h = mid[L - 2].find(make_key(h->id, tmp[n - L]));
                if (!h) break;
                if (h->log_bo <= 0.5f) keep = L;
            }
        }
        out_st.len = static_cast<uint8_t>(keep);
        for (int i = 0; i < keep; ++i) {
            out_st.words[i] = tmp[n - keep + i];
        }
        return lp;
    }

    inline LMState bos_state() const {
        LMState st;
        st.len = 1;
        st.words[0] = Vocab::BOS;
        return st;
    }

    inline LMState empty_state() const {
        return LMState{};
    }

    void save(const std::string& path) const {
        std::ofstream out(path, std::ios::binary);
        if (!out) {
            std::cerr << "Failed to write LM: " << path << "\n";
            std::exit(1);
        }
        uint32_t magic = 0x4D4B4E31u;
        uint32_t ord = static_cast<uint32_t>(order);
        out.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
        out.write(reinterpret_cast<const char*>(&ord), sizeof(ord));
        // Vocab inline
        uint32_t vn = static_cast<uint32_t>(vocab.id2str.size());
        out.write(reinterpret_cast<const char*>(&vn), sizeof(vn));
        for (const auto& s : vocab.id2str) {
            uint32_t len = static_cast<uint32_t>(s.size());
            out.write(reinterpret_cast<const char*>(&len), sizeof(len));
            out.write(s.data(), len);
        }
        uint64_t un = unigrams.size();
        out.write(reinterpret_cast<const char*>(&un), sizeof(un));
        out.write(reinterpret_cast<const char*>(unigrams.data()), un * sizeof(LMNode));
        uint32_t nm = static_cast<uint32_t>(mid.size());
        out.write(reinterpret_cast<const char*>(&nm), sizeof(nm));
        for (const auto& m : mid) m.save(out);
        if (order >= 2) top.save(out);
    }

    void load(const std::string& path) {
        std::ifstream in(path, std::ios::binary);
        if (!in) {
            std::cerr << "Failed to read LM: " << path << "\n";
            std::exit(1);
        }
        uint32_t magic = 0, ord = 0;
        in.read(reinterpret_cast<char*>(&magic), sizeof(magic));
        in.read(reinterpret_cast<char*>(&ord), sizeof(ord));
        if (magic != 0x4D4B4E31u) {
            std::cerr << "Bad LM magic in " << path << "\n";
            std::exit(1);
        }
        order = static_cast<int>(ord);
        vocab.id2str.clear();
        vocab.str2id.clear();
        uint32_t vn = 0;
        in.read(reinterpret_cast<char*>(&vn), sizeof(vn));
        vocab.id2str.reserve(vn);
        vocab.str2id.reserve(vn * 2);
        for (uint32_t i = 0; i < vn; ++i) {
            uint32_t len = 0;
            in.read(reinterpret_cast<char*>(&len), sizeof(len));
            std::string s(len, '\0');
            in.read(&s[0], len);
            vocab.id2str.push_back(s);
            vocab.str2id.emplace(s, i);
        }
        uint64_t un = 0;
        in.read(reinterpret_cast<char*>(&un), sizeof(un));
        unigrams.resize(un);
        in.read(reinterpret_cast<char*>(unigrams.data()), un * sizeof(LMNode));
        uint32_t nm = 0;
        in.read(reinterpret_cast<char*>(&nm), sizeof(nm));
        mid.resize(nm);
        for (uint32_t i = 0; i < nm; ++i) mid[i].load(in);
        if (order >= 2) top.load(in);
    }
};

}  // namespace smt
