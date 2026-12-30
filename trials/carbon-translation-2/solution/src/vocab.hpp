#pragma once
#include <cstdint>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

struct Vocab {
    // Reserved token IDs:
    // 0: <null> (used for alignment NULL word)
    // 1: <s>    (BOS)
    // 2: </s>   (EOS)
    // 3: <unk>  (OOV)
    static constexpr uint32_t ID_NULL = 0;
    static constexpr uint32_t ID_BOS  = 1;
    static constexpr uint32_t ID_EOS  = 2;
    static constexpr uint32_t ID_UNK  = 3;

    std::vector<std::string> id2str;
    std::unordered_map<std::string, uint32_t> str2id;
    std::vector<uint32_t> counts;

    Vocab() {
        add_special("<null>");
        add_special("<s>");
        add_special("</s>");
        add_special("<unk>");
    }

    uint32_t add_special(const std::string& s) {
        uint32_t id = static_cast<uint32_t>(id2str.size());
        id2str.push_back(s);
        str2id[s] = id;
        counts.push_back(0);
        return id;
    }

    uint32_t get_or_add(const std::string& s, bool count_tok = true) {
        auto it = str2id.find(s);
        if (it != str2id.end()) {
            if (count_tok) counts[it->second]++;
            return it->second;
        }
        uint32_t id = static_cast<uint32_t>(id2str.size());
        id2str.push_back(s);
        str2id.emplace(s, id);
        counts.push_back(count_tok ? 1 : 0);
        return id;
    }

    uint32_t lookup(const std::string& s) const {
        auto it = str2id.find(s);
        return (it != str2id.end()) ? it->second : ID_UNK;
    }

    size_t size() const { return id2str.size(); }
};

inline std::vector<std::vector<std::string>> read_tokenized_lines(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("Cannot open file: " + path);
    std::vector<std::vector<std::string>> lines;
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        std::istringstream iss(line);
        std::vector<std::string> toks;
        std::string w;
        while (iss >> w) toks.push_back(w);
        lines.push_back(std::move(toks));
    }
    return lines;
}

inline std::vector<std::vector<uint32_t>> encode_corpus(
    const std::vector<std::vector<std::string>>& raw,
    Vocab& vocab,
    bool add_new)
{
    std::vector<std::vector<uint32_t>> out;
    out.reserve(raw.size());
    for (const auto& sent : raw) {
        std::vector<uint32_t> ids;
        ids.reserve(sent.size());
        for (const auto& w : sent) {
            ids.push_back(add_new ? vocab.get_or_add(w, true) : vocab.lookup(w));
        }
        out.push_back(std::move(ids));
    }
    return out;
}
