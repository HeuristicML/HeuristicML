#pragma once
#include "common.hpp"

namespace smt {

static constexpr uint32_t NT1_ID = 0xFFFFFFFEU;
static constexpr uint32_t NT2_ID = 0xFFFFFFFDU;
static constexpr uint32_t NT_SRC_ID = 0xFFFFFFFCU; // unified NT marker on source side

inline bool is_nt(uint32_t id) { return id >= NT_SRC_ID; }

struct HRuleEntry {
    uint32_t tgt_off;
    uint16_t tgt_len;
    uint16_t flags; // bit0: c==1, bit1: c==2, bit2: swap(2NT), bit3: mono(2NT), bit4: has_nt(1/2NT)
    uint32_t c_fe;
    uint32_t c_f;
    float log_p_fe;
    float log_p_ef;
    float log_lex_fe;
    float log_lex_ef;
};

struct HRuleSrcKey {
    uint64_t hash;
    uint32_t src_off;
    uint16_t src_len;
    uint16_t n_nt;
    uint32_t ent_off;
    uint32_t ent_end;
};

// Source pattern trie node for O(1) amortized CKY+ matching
struct HTrieNode {
    uint32_t key_idx = UINT32_MAX; // valid rule group index if non-empty
    uint32_t nt_child = UINT32_MAX;
    uint32_t term_off = 0;
    uint32_t term_end = 0;
};

struct HTrieEdge {
    uint32_t tok;
    uint32_t node;
};

class HieroGrammar {
public:
    Vocab src_vocab;
    Vocab tgt_vocab;
    int max_span = 12;
    std::vector<uint32_t> src_pool;
    std::vector<uint32_t> tgt_pool;
    std::vector<HRuleEntry> entries;
    std::vector<HRuleSrcKey> keys;

    std::vector<HTrieNode> trie;
    std::vector<HTrieEdge> trie_edges;

    void build_trie() {
        struct BuildNode {
            uint32_t key_idx = UINT32_MAX;
            uint32_t nt_child = UINT32_MAX;
            std::vector<std::pair<uint32_t, uint32_t>> terms;
        };
        std::vector<BuildNode> bn(1);
        auto get_term = [&](uint32_t cur, uint32_t tok) -> uint32_t {
            for (const auto& p : bn[cur].terms) if (p.first == tok) return p.second;
            uint32_t nid = static_cast<uint32_t>(bn.size());
            bn.emplace_back();
            bn[cur].terms.emplace_back(tok, nid);
            return nid;
        };
        for (uint32_t ki = 0; ki < static_cast<uint32_t>(keys.size()); ++ki) {
            const auto& k = keys[ki];
            uint32_t cur = 0;
            for (int i = 0; i < k.src_len; ++i) {
                uint32_t tok = src_pool[k.src_off + i];
                if (is_nt(tok)) {
                    if (bn[cur].nt_child == UINT32_MAX) {
                        uint32_t nid = static_cast<uint32_t>(bn.size());
                        bn.emplace_back();
                        bn[cur].nt_child = nid;
                    }
                    cur = bn[cur].nt_child;
                } else {
                    cur = get_term(cur, tok);
                }
            }
            bn[cur].key_idx = ki;
        }
        trie.resize(bn.size());
        size_t tot_e = 0;
        for (const auto& n : bn) tot_e += n.terms.size();
        trie_edges.reserve(tot_e);
        for (size_t i = 0; i < bn.size(); ++i) {
            auto& tn = trie[i];
            tn.key_idx = bn[i].key_idx;
            tn.nt_child = bn[i].nt_child;
            std::sort(bn[i].terms.begin(), bn[i].terms.end());
            tn.term_off = static_cast<uint32_t>(trie_edges.size());
            for (const auto& p : bn[i].terms) trie_edges.push_back({p.first, p.second});
            tn.term_end = static_cast<uint32_t>(trie_edges.size());
        }
    }

    inline uint32_t step_term(uint32_t node, uint32_t tok) const {
        const HTrieNode& tn = trie[node];
        uint32_t lo = tn.term_off, hi = tn.term_end;
        while (lo < hi) {
            uint32_t mid = lo + ((hi - lo) >> 1);
            uint32_t mt = trie_edges[mid].tok;
            if (mt == tok) return trie_edges[mid].node;
            if (mt < tok) lo = mid + 1;
            else hi = mid;
        }
        return UINT32_MAX;
    }

    void save(const std::string& path) const {
        std::ofstream ofs(path, std::ios::binary);
        if (!ofs) { std::cerr << "Error writing grammar: " << path << "\n"; std::exit(1); }
        uint32_t magic = 0x48494531U;
        ofs.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
        ofs.write(reinterpret_cast<const char*>(&max_span), sizeof(max_span));
        src_vocab.save(ofs);
        tgt_vocab.save(ofs);
        auto wv = [&](const auto& v) {
            uint64_t n = v.size();
            ofs.write(reinterpret_cast<const char*>(&n), sizeof(n));
            if (n) ofs.write(reinterpret_cast<const char*>(v.data()), n * sizeof(v[0]));
        };
        wv(src_pool); wv(tgt_pool); wv(entries); wv(keys);
    }

    void load(const std::string& path) {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) { std::cerr << "Error reading grammar: " << path << "\n"; std::exit(1); }
        uint32_t magic = 0;
        ifs.read(reinterpret_cast<char*>(&magic), sizeof(magic));
        if (magic != 0x48494531U) { std::cerr << "Bad grammar magic\n"; std::exit(1); }
        ifs.read(reinterpret_cast<char*>(&max_span), sizeof(max_span));
        src_vocab.load(ifs);
        tgt_vocab.load(ifs);
        auto rv = [&](auto& v) {
            uint64_t n = 0;
            ifs.read(reinterpret_cast<char*>(&n), sizeof(n));
            v.resize(n);
            if (n) ifs.read(reinterpret_cast<char*>(v.data()), n * sizeof(v[0]));
        };
        rv(src_pool); rv(tgt_pool); rv(entries); rv(keys);
        build_trie();
    }
};

} // namespace smt
