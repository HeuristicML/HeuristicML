#pragma once
#include "common.hpp"

namespace smt {

struct CtxNode {
    float log_bow;
    uint32_t ent_off;
    uint32_t ent_end;
    uint32_t child_off;
    uint32_t child_end;
};

struct WordProb {
    uint32_t word;
    float log_prob;
};

struct WordChild {
    uint32_t prev_word;
    uint32_t node_id;
};

class MKNLM {
public:
    Vocab vocab;
    int order = 5;
    bool reverse = false;
    std::vector<float> uni_lp;        // [vocab.size()]
    std::vector<CtxNode> nodes;       // node 0 = empty context (only used for children -> order 2 contexts)
    std::vector<WordProb> entries;    // flat sorted per node by word
    std::vector<WordChild> children;  // flat sorted per node by prev_word
    // Also map unigram word -> order-2 context node_id (UINT32_MAX if absent)
    std::vector<uint32_t> uni_ctx;

    void load(const std::string& path) {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) { std::cerr << "Error opening LM: " << path << "\n"; std::exit(1); }
        uint32_t magic = 0;
        ifs.read(reinterpret_cast<char*>(&magic), sizeof(magic));
        if (magic != 0x4D4B4E31U) { std::cerr << "Bad LM magic\n"; std::exit(1); }
        ifs.read(reinterpret_cast<char*>(&order), sizeof(order));
        uint8_t rev = 0;
        ifs.read(reinterpret_cast<char*>(&rev), sizeof(rev));
        reverse = (rev != 0);
        vocab.load(ifs);
        uint32_t V = static_cast<uint32_t>(vocab.size());
        uni_lp.resize(V);
        ifs.read(reinterpret_cast<char*>(uni_lp.data()), V * sizeof(float));
        uni_ctx.resize(V);
        ifs.read(reinterpret_cast<char*>(uni_ctx.data()), V * sizeof(uint32_t));
        uint64_t nn = 0, ne = 0, nc = 0;
        ifs.read(reinterpret_cast<char*>(&nn), sizeof(nn));
        ifs.read(reinterpret_cast<char*>(&ne), sizeof(ne));
        ifs.read(reinterpret_cast<char*>(&nc), sizeof(nc));
        nodes.resize(nn);
        entries.resize(ne);
        children.resize(nc);
        if (nn) ifs.read(reinterpret_cast<char*>(nodes.data()), nn * sizeof(CtxNode));
        if (ne) ifs.read(reinterpret_cast<char*>(entries.data()), ne * sizeof(WordProb));
        if (nc) ifs.read(reinterpret_cast<char*>(children.data()), nc * sizeof(WordChild));
    }

    void save(const std::string& path) const {
        std::ofstream ofs(path, std::ios::binary);
        if (!ofs) { std::cerr << "Error writing LM: " << path << "\n"; std::exit(1); }
        uint32_t magic = 0x4D4B4E31U;
        ofs.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
        ofs.write(reinterpret_cast<const char*>(&order), sizeof(order));
        uint8_t rev = reverse ? 1 : 0;
        ofs.write(reinterpret_cast<const char*>(&rev), sizeof(rev));
        vocab.save(ofs);
        ofs.write(reinterpret_cast<const char*>(uni_lp.data()), uni_lp.size() * sizeof(float));
        ofs.write(reinterpret_cast<const char*>(uni_ctx.data()), uni_ctx.size() * sizeof(uint32_t));
        uint64_t nn = nodes.size(), ne = entries.size(), nc = children.size();
        ofs.write(reinterpret_cast<const char*>(&nn), sizeof(nn));
        ofs.write(reinterpret_cast<const char*>(&ne), sizeof(ne));
        ofs.write(reinterpret_cast<const char*>(&nc), sizeof(nc));
        if (nn) ofs.write(reinterpret_cast<const char*>(nodes.data()), nn * sizeof(CtxNode));
        if (ne) ofs.write(reinterpret_cast<const char*>(entries.data()), ne * sizeof(WordProb));
        if (nc) ofs.write(reinterpret_cast<const char*>(children.data()), nc * sizeof(WordChild));
    }

    // Score log P(word | ctx[0..len-1]) where ctx is chronological [oldest .. most_recent]
    inline float score(uint32_t word, const uint32_t* ctx, int len) const {
        float best_lp = (word < uni_lp.size()) ? uni_lp[word] : uni_lp[UNK_ID];
        if (len <= 0 || order <= 1) return best_lp;
        int max_k = std::min(len, order - 1);
        uint32_t w1 = ctx[len - 1];
        if (w1 >= uni_ctx.size()) return best_lp;
        uint32_t cur = uni_ctx[w1];
        if (cur == UINT32_MAX) return best_lp;
        float bow_acc = 0.0f;

        for (int k = 1; ; ++k) {
            const CtxNode& nd = nodes[cur];
            // binary search word in entries[ent_off..ent_end)
            uint32_t lo = nd.ent_off, hi = nd.ent_end;
            bool found = false;
            while (lo < hi) {
                uint32_t mid = lo + ((hi - lo) >> 1);
                uint32_t mw = entries[mid].word;
                if (mw == word) {
                    best_lp = entries[mid].log_prob;
                    bow_acc = 0.0f;
                    found = true;
                    break;
                }
                if (mw < word) lo = mid + 1;
                else hi = mid;
            }
            if (!found) bow_acc += nd.log_bow;
            if (k >= max_k) break;
            // step to ctx[len - 1 - k]
            uint32_t pw = ctx[len - 1 - k];
            uint32_t clo = nd.child_off, chi = nd.child_end;
            uint32_t nxt = UINT32_MAX;
            while (clo < chi) {
                uint32_t mid = clo + ((chi - clo) >> 1);
                uint32_t mw = children[mid].prev_word;
                if (mw == pw) { nxt = children[mid].node_id; break; }
                if (mw < pw) clo = mid + 1;
                else chi = mid;
            }
            if (nxt == UINT32_MAX) break;
            cur = nxt;
        }
        return best_lp + bow_acc;
    }

    // Score sentence with BOS and EOS added (respecting reverse flag)
    float score_sentence(const std::vector<uint32_t>& seq, bool include_eos = true) const {
        if (reverse) {
            std::vector<uint32_t> rev;
            rev.reserve(seq.size() + 2);
            rev.push_back(BOS_ID);
            for (int i = static_cast<int>(seq.size()) - 1; i >= 0; --i) rev.push_back(seq[i]);
            if (include_eos) rev.push_back(EOS_ID);
            float total = 0.0f;
            for (size_t i = 1; i < rev.size(); ++i) {
                int start = std::max(0, static_cast<int>(i) - (order - 1));
                total += score(rev[i], rev.data() + start, static_cast<int>(i) - start);
            }
            return total;
        } else {
            std::vector<uint32_t> s;
            s.reserve(seq.size() + 2);
            s.push_back(BOS_ID);
            for (uint32_t w : seq) s.push_back(w);
            if (include_eos) s.push_back(EOS_ID);
            float total = 0.0f;
            for (size_t i = 1; i < s.size(); ++i) {
                int start = std::max(0, static_cast<int>(i) - (order - 1));
                total += score(s[i], s.data() + start, static_cast<int>(i) - start);
            }
            return total;
        }
    }

    // Fast lookup of exact internal unigram/bigram/... score using raw IDs already mapped to LM vocab
    // Return longest valid matching history length (0..order-1) for optional state minimization
    int score_with_hlen(uint32_t word, const uint32_t* ctx, int len, float& out_lp) const {
        out_lp = score(word, ctx, len);
        return std::min(len, order - 1);
    }

    // Map external word string to LM vocab ID
    inline uint32_t word_id(const std::string& tok) const { return vocab.get(tok); }
};

} // namespace smt
