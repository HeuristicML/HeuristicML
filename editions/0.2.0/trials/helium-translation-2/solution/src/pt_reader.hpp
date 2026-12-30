#pragma once
#include "common.hpp"

namespace smt {

struct PhraseEntry {
    uint32_t tgt_off;   // offset into pt.tgt_pool
    uint16_t tgt_len;
    uint16_t flags;     // bit0: c_fe == 1, bit1: c_fe == 2
    uint32_t c_fe;
    uint32_t c_f;
    float log_p_fe;     // log P(e|f)
    float log_p_ef;     // log P(f|e)
    float log_lex_fe;   // log lex(e|f)
    float log_lex_ef;   // log lex(f|e)
    float reord_fwd[4]; // m, s, dl, dr (log probs)
    float reord_bwd[4]; // m, s, dl, dr (log probs)
};

struct SrcPhraseKey {
    uint64_t hash;
    uint32_t src_off;
    uint16_t src_len;
    uint16_t pad;
    uint32_t ent_off;
    uint32_t ent_end;
};

class PhraseTable {
public:
    Vocab src_vocab;
    Vocab tgt_vocab;
    int max_phrase_len = 7;
    float prior_fwd[4] = {-0.5f, -1.5f, -2.5f, -2.5f};
    float prior_bwd[4] = {-0.5f, -1.5f, -2.5f, -2.5f};
    float len_ratio_mean = 1.056f;
    float len_ratio_std = 0.16f;

    std::vector<uint32_t> src_pool;
    std::vector<uint32_t> tgt_pool;
    std::vector<PhraseEntry> entries;
    std::vector<SrcPhraseKey> keys;
    // Open-addressing hash index into keys[] (UINT32_MAX = empty)
    std::vector<uint32_t> htab;
    uint64_t hmask = 0;

    void build_index() {
        size_t cap = 16;
        while (cap < keys.size() * 2 + 16) cap <<= 1;
        htab.assign(cap, UINT32_MAX);
        hmask = cap - 1;
        for (uint32_t i = 0; i < static_cast<uint32_t>(keys.size()); ++i) {
            size_t slot = static_cast<size_t>(keys[i].hash) & hmask;
            while (htab[slot] != UINT32_MAX) slot = (slot + 1) & hmask;
            htab[slot] = i;
        }
    }

    // Returns pointer to SrcPhraseKey or nullptr
    const SrcPhraseKey* find(const uint32_t* src_ids, int len) const {
        if (len <= 0 || len > max_phrase_len || htab.empty()) return nullptr;
        uint64_t h = hash_u32_vec(src_ids, static_cast<size_t>(len));
        size_t slot = static_cast<size_t>(h) & hmask;
        while (true) {
            uint32_t idx = htab[slot];
            if (idx == UINT32_MAX) return nullptr;
            const SrcPhraseKey& k = keys[idx];
            if (k.hash == h && k.src_len == len) {
                bool eq = true;
                for (int i = 0; i < len; ++i) {
                    if (src_pool[k.src_off + i] != src_ids[i]) { eq = false; break; }
                }
                if (eq) return &k;
            }
            slot = (slot + 1) & hmask;
        }
    }

    void save(const std::string& path) const {
        std::ofstream ofs(path, std::ios::binary);
        if (!ofs) { std::cerr << "Error writing PT: " << path << "\n"; std::exit(1); }
        uint32_t magic = 0x50544231U;
        ofs.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
        ofs.write(reinterpret_cast<const char*>(&max_phrase_len), sizeof(max_phrase_len));
        ofs.write(reinterpret_cast<const char*>(prior_fwd), sizeof(prior_fwd));
        ofs.write(reinterpret_cast<const char*>(prior_bwd), sizeof(prior_bwd));
        ofs.write(reinterpret_cast<const char*>(&len_ratio_mean), sizeof(len_ratio_mean));
        ofs.write(reinterpret_cast<const char*>(&len_ratio_std), sizeof(len_ratio_std));
        src_vocab.save(ofs);
        tgt_vocab.save(ofs);
        auto write_vec = [&](const auto& v) {
            uint64_t n = v.size();
            ofs.write(reinterpret_cast<const char*>(&n), sizeof(n));
            if (n) ofs.write(reinterpret_cast<const char*>(v.data()), n * sizeof(v[0]));
        };
        write_vec(src_pool);
        write_vec(tgt_pool);
        write_vec(entries);
        write_vec(keys);
    }

    void load(const std::string& path) {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) { std::cerr << "Error reading PT: " << path << "\n"; std::exit(1); }
        uint32_t magic = 0;
        ifs.read(reinterpret_cast<char*>(&magic), sizeof(magic));
        if (magic != 0x50544231U) { std::cerr << "Bad PT magic\n"; std::exit(1); }
        ifs.read(reinterpret_cast<char*>(&max_phrase_len), sizeof(max_phrase_len));
        ifs.read(reinterpret_cast<char*>(prior_fwd), sizeof(prior_fwd));
        ifs.read(reinterpret_cast<char*>(prior_bwd), sizeof(prior_bwd));
        ifs.read(reinterpret_cast<char*>(&len_ratio_mean), sizeof(len_ratio_mean));
        ifs.read(reinterpret_cast<char*>(&len_ratio_std), sizeof(len_ratio_std));
        src_vocab.load(ifs);
        tgt_vocab.load(ifs);
        auto read_vec = [&](auto& v) {
            uint64_t n = 0;
            ifs.read(reinterpret_cast<char*>(&n), sizeof(n));
            v.resize(n);
            if (n) ifs.read(reinterpret_cast<char*>(v.data()), n * sizeof(v[0]));
        };
        read_vec(src_pool);
        read_vec(tgt_pool);
        read_vec(entries);
        read_vec(keys);
        build_index();
    }
};

} // namespace smt
