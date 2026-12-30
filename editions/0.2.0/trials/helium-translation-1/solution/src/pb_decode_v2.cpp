#include "lm_mkn.hpp"
#include <chrono>
#include <iomanip>
#include <queue>
#include <unordered_set>

using namespace smt;

static constexpr int NUM_FEATS = 20;
static constexpr int MAX_PLEN = 7;
// Features:
//  0: lm (word MKN log prob)
//  1: wp (word penalty: +|e|)
//  2: pp (phrase penalty: +1)
//  3: dist (distortion: -|prev_fe+1 - fs|)
//  4: log p(f|e)
//  5: log lex(f|e)
//  6: log p(e|f)
//  7: log lex(e|f)
//  8..11: hier-mslr prev (0=M, 1=S, 2=DR_right, 3=DL_left)
// 12..15: hier-mslr next (0=M, 1=S, 2=DL_left, 3=DR_right)
// 16: singleton penalty (count == 1 ? -1.0 : 0.0)
// 17: oov penalty (-1.0 per OOV word)
// 18: cls_lm (optional online 7-gram Och class MKN log prob)
// 19: log_count (log(1 + min(count, 50)))

struct PhraseOpt {
    std::vector<uint32_t> lm_words;
    std::vector<uint32_t> clm_words;
    std::vector<std::string> out_strs;
    std::vector<uint32_t> pt_tgt_ids;
    uint32_t count = 0;
    uint64_t aln_mask = 0;
    float feat[12];
    float internal_lm = 0.0f;
    float internal_clm = 0.0f;
    float log_cnt = 0.0f;
    float pre_score = 0.0f;
    bool is_oov = false;
    bool is_singleton = false;
};

struct SrcSpanKey {
    uint8_t len = 0;
    uint32_t tok[MAX_PLEN] = {};
    bool operator==(const SrcSpanKey& o) const {
        if (len != o.len) return false;
        for (uint8_t i = 0; i < len; ++i) if (tok[i] != o.tok[i]) return false;
        return true;
    }
};

struct SrcSpanHash {
    size_t operator()(const SrcSpanKey& k) const {
        uint64_t h = 0x9e3779b97f4a7c15ULL ^ k.len;
        for (uint8_t i = 0; i < k.len; ++i) h = splitmix64(h * 1000003ULL + k.tok[i] + 19ULL);
        return static_cast<size_t>(h);
    }
};

struct Cov {
    uint64_t w[4] = {0, 0, 0, 0};
    bool operator==(const Cov& o) const {
        return w[0] == o.w[0] && w[1] == o.w[1] && w[2] == o.w[2] && w[3] == o.w[3];
    }
    uint64_t hash() const {
        uint64_t h = splitmix64(w[0] + 17ULL);
        h = splitmix64(h ^ splitmix64(w[1] + 31ULL));
        h = splitmix64(h ^ splitmix64(w[2] + 53ULL));
        h = splitmix64(h ^ splitmix64(w[3] + 97ULL));
        return h;
    }
    inline bool get(int i) const { return (w[i >> 6] >> (i & 63)) & 1ULL; }
    inline void set_span(int fs, int fe) {
        for (int i = fs; i <= fe; ++i) w[i >> 6] |= (1ULL << (i & 63));
    }
    inline int first_uncov(int S) const {
        for (int b = 0; b < 4; ++b) {
            int base = b << 6;
            if (base >= S) break;
            uint64_t inv = ~w[b];
            if (inv != 0) {
                int pos = base + __builtin_ctzll(inv);
                return (pos < S) ? pos : S;
            }
        }
        return S;
    }
};

struct RecombKey {
    Cov cov;
    int16_t prev_fe;
    int16_t prev_fs;
    LMState lm;
    uint32_t clm_hash;  // compact hash of last 4 class tokens for fast recomb (keeps beam crisp!)
    bool operator==(const RecombKey& o) const {
        return prev_fe == o.prev_fe && prev_fs == o.prev_fs && clm_hash == o.clm_hash && cov == o.cov && lm == o.lm;
    }
};

struct RecombHash {
    size_t operator()(const RecombKey& k) const {
        uint64_t h = k.cov.hash();
        h = splitmix64(h ^ (static_cast<uint64_t>(static_cast<uint16_t>(k.prev_fe)) * 1000003ULL));
        h = splitmix64(h ^ (static_cast<uint64_t>(static_cast<uint16_t>(k.prev_fs)) * 1000033ULL));
        h = splitmix64(h ^ (static_cast<uint64_t>(k.clm_hash) * 2654435761ULL));
        h = splitmix64(h ^ k.lm.hash());
        return static_cast<size_t>(h);
    }
};

struct Arc {
    int prev_node = -1;
    const PhraseOpt* opt = nullptr;
    float delta_score = 0.0f;
    float delta_feat[NUM_FEATS];
    uint8_t fs = 0, fe = 0;
};

struct HypNode {
    Cov cov;
    int16_t prev_fs = -1;
    int16_t prev_fe = -1;
    LMState lm;
    LMState clm;
    float prev_next_mslr[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float best_g = -1e30f;
    float h = 0.0f;
    float best_f = -1e30f;
    int best_arc = 0;
    std::vector<Arc> arcs;
};

inline int orient_prev(int p_fs, int p_fe, int fs, int fe) {
    if (p_fe + 1 == fs) return 0;
    if (fe + 1 == p_fs) return 1;
    if (p_fe < fs) return 2;
    return 3;
}

inline int orient_next(int p_fs, int p_fe, int fs, int fe) {
    if (p_fe + 1 == fs) return 0;
    if (fe + 1 == p_fs) return 1;
    if (fe < p_fs) return 2;
    return 3;
}

float compute_internal_lm(const MKNLM& lm, const std::vector<uint32_t>& words) {
    float s = 0.0f;
    LMState st = lm.empty_state();
    for (uint32_t w : words) {
        LMState nst;
        s += lm.score_step(st, w, nst);
        st = nst;
    }
    return s;
}

void parse_weights(const std::string& w_str, std::vector<float>& w) {
    w.assign(NUM_FEATS, 0.0f);
    std::stringstream ss(w_str);
    std::string tok;
    int i = 0;
    while (std::getline(ss, tok, ',') && i < NUM_FEATS) w[i++] = std::strtof(tok.c_str(), nullptr);
}

void load_weights_file(const std::string& path, std::vector<float>& w) {
    std::ifstream in(path);
    if (!in) { std::cerr << "Cannot open weights file: " << path << "\n"; std::exit(1); }
    std::string line;
    std::getline(in, line);
    parse_weights(line, w);
}

static inline uint32_t hash_clm_tail(const LMState& st) {
    uint64_t h = 0x123456789ULL;
    int s = (st.len > 4) ? (st.len - 4) : 0;
    for (int i = s; i < st.len; ++i) h = splitmix64(h * 1000003ULL + st.words[i] + 7ULL);
    return static_cast<uint32_t>(h);
}

int main(int argc, char** argv) {
    std::string pt_path, lm_path, clm_path, cmap_path, in_path, out_path, nbest_out, nbest_aln_out, weights_str, weights_file;
    int stack_size = 150;
    int dist_limit = 10;
    int max_opts = 15;
    int nbest = 1;
    int num_threads = get_num_threads(4);
    float beam_thresh = 7.0f;
    bool use_unk_lm = true;
    int max_clm_order = 7;

    std::vector<float> W = {
        0.50f, 1.50f, 0.20f, 0.12f,
        0.35f, 0.20f, 0.30f, 0.20f,
        0.40f, 0.15f, 0.15f, 0.15f,
        0.80f, 0.10f, 0.20f, 0.10f,
        1.20f, 2.50f, 0.35f, 0.05f
    };

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() { return argv[++i]; };
        if (a == "--pt") pt_path = next();
        else if (a == "--lm") lm_path = next();
        else if (a == "--cls_lm") clm_path = next();
        else if (a == "--cls_map") cmap_path = next();
        else if (a == "--in") in_path = next();
        else if (a == "--out") out_path = next();
        else if (a == "--nbest_out") nbest_out = next();
        else if (a == "--nbest_aln_out") nbest_aln_out = next();
        else if (a == "--nbest") nbest = std::atoi(next());
        else if (a == "--weights") { weights_str = next(); parse_weights(weights_str, W); }
        else if (a == "--weights_file") { weights_file = next(); load_weights_file(weights_file, W); }
        else if (a == "--stack") stack_size = std::atoi(next());
        else if (a == "--dl") dist_limit = std::atoi(next());
        else if (a == "--max_opts") max_opts = std::atoi(next());
        else if (a == "--beam") beam_thresh = std::atof(next());
        else if (a == "--threads") num_threads = std::atoi(next());
        else if (a == "--unk_lm") use_unk_lm = (std::atoi(next()) != 0);
        else { std::cerr << "Unknown arg: " << a << "\n"; return 1; }
    }
    if (pt_path.empty() || lm_path.empty() || in_path.empty() || out_path.empty()) {
        std::cerr << "Usage: pb_decode_v2 --pt PT --lm LM --in IN --out OUT [opts]\n";
        return 1;
    }

    auto t0 = std::chrono::steady_clock::now();
    MKNLM lm;
    lm.load(lm_path);

    bool use_clm = (!clm_path.empty() && !cmap_path.empty() && std::abs(W[18]) > 1e-6f);
    MKNLM clm;
    std::unordered_map<std::string, std::string> word2cstr;
    uint32_t clm_c0 = 0;
    if (use_clm) {
        clm.load(clm_path);
        (void)max_clm_order;
        std::ifstream fc(cmap_path);
        std::string w; int c;
        while (fc >> w >> c) word2cstr[w] = "C" + std::to_string(c);
        clm_c0 = clm.word_id("C0");
    }

    Vocab pt_src_v, pt_tgt_v;
    pt_src_v.load(pt_path + ".src_v");
    pt_tgt_v.load(pt_path + ".tgt_v");

    std::vector<uint32_t> tgt2lm(pt_tgt_v.size(), Vocab::UNK);
    std::vector<uint32_t> tgt2clm(pt_tgt_v.size(), clm_c0);
    for (uint32_t i = 0; i < pt_tgt_v.size(); ++i) {
        tgt2lm[i] = lm.word_id(pt_tgt_v.id2str[i]);
        if (use_clm) {
            auto it = word2cstr.find(pt_tgt_v.id2str[i]);
            tgt2clm[i] = (it == word2cstr.end()) ? clm_c0 : clm.word_id(it->second);
        }
    }

    std::vector<std::vector<std::string>> raw_inputs;
    std::vector<std::vector<uint32_t>> src_ids;
    std::unordered_set<SrcSpanKey, SrcSpanHash> active_spans;
    active_spans.reserve(1 << 20);
    {
        std::ifstream fin(in_path);
        std::string line;
        std::vector<std::string> toks;
        while (std::getline(fin, line)) {
            split_ws(line, toks);
            raw_inputs.push_back(toks);
            std::vector<uint32_t> ids;
            ids.reserve(toks.size());
            for (const auto& w : toks) ids.push_back(pt_src_v.get(w));
            int S = static_cast<int>(ids.size());
            for (int fs = 0; fs < S; ++fs) {
                if (ids[fs] == Vocab::UNK) continue;
                SrcSpanKey k;
                for (int len = 1; len <= MAX_PLEN && fs + len <= S; ++len) {
                    uint32_t wid = ids[fs + len - 1];
                    if (wid == Vocab::UNK) break;
                    k.len = static_cast<uint8_t>(len);
                    k.tok[len - 1] = wid;
                    active_spans.insert(k);
                }
            }
            src_ids.push_back(std::move(ids));
        }
    }
    std::cerr << "[pb_v2] Input sents=" << raw_inputs.size()
              << " active_spans=" << active_spans.size() << " use_clm=" << use_clm << "\n";

    std::unordered_map<SrcSpanKey, std::vector<PhraseOpt>, SrcSpanHash> pt;
    pt.reserve(active_spans.size() * 2);
    {
        struct BufReader {
            FILE* f = nullptr;
            std::vector<uint8_t> buf;
            size_t pos = 0, len = 0;
            explicit BufReader(const std::string& p) : f(std::fopen(p.c_str(), "rb")), buf(1 << 22) {
                if (!f) { std::cerr << "Cannot open PT: " << p << "\n"; std::exit(1); }
            }
            ~BufReader() { if (f) std::fclose(f); }
            inline void ensure(size_t n) {
                if (pos + n > len) {
                    size_t rem = len - pos;
                    if (rem > 0) std::memmove(buf.data(), buf.data() + pos, rem);
                    pos = 0;
                    len = rem + std::fread(buf.data() + rem, 1, buf.size() - rem, f);
                }
            }
            inline void read(void* dst, size_t n) {
                ensure(n);
                std::memcpy(dst, buf.data() + pos, n);
                pos += n;
            }
            inline void skip(size_t n) {
                if (pos + n <= len) { pos += n; return; }
                size_t rem = len - pos;
                pos = len = 0;
                if (n - rem >= buf.size()) std::fseek(f, static_cast<long>(n - rem), SEEK_CUR);
                else { ensure(n - rem); pos += (n - rem); }
            }
        } in(pt_path);
        uint32_t magic = 0, ml = 0;
        uint64_t tot_src = 0, tot_pairs = 0;
        in.read(&magic, sizeof(magic));
        in.read(&ml, sizeof(ml));
        in.read(&tot_src, sizeof(tot_src));
        in.read(&tot_pairs, sizeof(tot_pairs));
        if (magic != 0x50544231u) { std::cerr << "Bad PT magic\n"; return 1; }

        uint32_t fbuf[MAX_PLEN], ebuf[MAX_PLEN];
        float feat_buf[12];
        for (uint64_t s = 0; s < tot_src; ++s) {
            uint8_t fl = 0;
            uint16_t no = 0;
            in.read(&fl, 1);
            in.read(fbuf, fl * sizeof(uint32_t));
            in.read(&no, sizeof(no));
            SrcSpanKey k;
            k.len = fl;
            std::memcpy(k.tok, fbuf, fl * sizeof(uint32_t));
            if (active_spans.find(k) == active_spans.end()) {
                for (uint16_t j = 0; j < no; ++j) {
                    uint8_t el = 0;
                    in.read(&el, 1);
                    in.skip(el * sizeof(uint32_t) + sizeof(uint64_t) + sizeof(uint32_t) + sizeof(feat_buf));
                }
                continue;
            }
            auto& vec = pt[k];
            vec.reserve(no);
            for (uint16_t j = 0; j < no; ++j) {
                uint8_t el = 0;
                uint64_t aln_mask = 0;
                uint32_t cnt = 0;
                in.read(&el, 1);
                in.read(ebuf, el * sizeof(uint32_t));
                in.read(&aln_mask, sizeof(aln_mask));
                in.read(&cnt, sizeof(cnt));
                in.read(feat_buf, sizeof(feat_buf));
                PhraseOpt o;
                o.aln_mask = aln_mask;
                o.pt_tgt_ids.assign(ebuf, ebuf + el);
                o.lm_words.resize(el);
                if (use_clm) o.clm_words.resize(el);
                for (uint8_t i = 0; i < el; ++i) {
                    o.lm_words[i] = tgt2lm[ebuf[i]];
                    if (use_clm) o.clm_words[i] = tgt2clm[ebuf[i]];
                }
                o.count = cnt;
                o.is_singleton = (cnt == 1);
                o.log_cnt = std::log1p(static_cast<float>(std::min<uint32_t>(cnt, 50u)));
                std::memcpy(o.feat, feat_buf, sizeof(feat_buf));
                o.internal_lm = compute_internal_lm(lm, o.lm_words);
                o.internal_clm = use_clm ? compute_internal_lm(clm, o.clm_words) : 0.0f;
                o.pre_score = W[0] * o.internal_lm
                            + W[1] * static_cast<float>(el)
                            + W[2] * 1.0f
                            + W[4] * o.feat[0] + W[5] * o.feat[1]
                            + W[6] * o.feat[2] + W[7] * o.feat[3]
                            + W[16] * (o.is_singleton ? -1.0f : 0.0f)
                            + W[18] * o.internal_clm
                            + W[19] * o.log_cnt;
                vec.push_back(std::move(o));
            }
            if (static_cast<int>(vec.size()) > max_opts) {
                std::partial_sort(vec.begin(), vec.begin() + max_opts, vec.end(),
                                  [](const PhraseOpt& a, const PhraseOpt& b) { return a.pre_score > b.pre_score; });
                vec.resize(max_opts);
            } else {
                std::sort(vec.begin(), vec.end(),
                          [](const PhraseOpt& a, const PhraseOpt& b) { return a.pre_score > b.pre_score; });
            }
        }
    }
    auto t_load = std::chrono::steady_clock::now();
    std::cerr << "[pb_v2] Filtered PT entries=" << pt.size()
              << " load_time=" << std::chrono::duration<double>(t_load - t0).count() << "s\n";

    std::vector<std::string> out_lines(raw_inputs.size());
    std::vector<std::vector<std::pair<std::string, std::array<float, NUM_FEATS>>>> nbest_res;
    std::vector<std::vector<float>> nbest_scores;
    std::vector<std::vector<std::string>> nbest_alns;
    if (!nbest_out.empty() && nbest > 0) {
        nbest_res.resize(raw_inputs.size());
        nbest_scores.resize(raw_inputs.size());
        if (!nbest_aln_out.empty()) nbest_alns.resize(raw_inputs.size());
    }

    auto decode_chunk = [&](const std::vector<std::string>& raw_toks,
                            const std::vector<uint32_t>& sids,
                            int want_nbest,
                            std::vector<std::pair<std::string, std::array<float, NUM_FEATS>>>* out_nb,
                            std::vector<float>* out_sc,
                            std::vector<std::string>* out_al) -> std::string {
        int S = static_cast<int>(sids.size());
        if (S == 0) return "";
        std::vector<const std::vector<PhraseOpt>*> span_opts(static_cast<size_t>(S) * S, nullptr);
        std::vector<std::vector<PhraseOpt>> singleton_oov_vecs(S);

        for (int fs = 0; fs < S; ++fs) {
            SrcSpanKey k;
            for (int len = 1; len <= MAX_PLEN && fs + len <= S; ++len) {
                int fe = fs + len - 1;
                if (sids[fe] == Vocab::UNK) break;
                k.len = static_cast<uint8_t>(len);
                k.tok[len - 1] = sids[fe];
                auto it = pt.find(k);
                if (it != pt.end()) span_opts[fs * S + fe] = &it->second;
            }
            if (!span_opts[fs * S + fs]) {
                PhraseOpt o;
                o.is_oov = true;
                o.out_strs.push_back(raw_toks[fs]);
                o.lm_words.push_back(use_unk_lm ? lm.word_id(raw_toks[fs]) : Vocab::UNK);
                if (use_clm) {
                    auto it = word2cstr.find(raw_toks[fs]);
                    o.clm_words.push_back(it == word2cstr.end() ? clm_c0 : clm.word_id(it->second));
                }
                std::memset(o.feat, 0, sizeof(o.feat));
                o.internal_lm = compute_internal_lm(lm, o.lm_words);
                o.internal_clm = use_clm ? compute_internal_lm(clm, o.clm_words) : 0.0f;
                o.pre_score = W[0] * o.internal_lm + W[1] * 1.0f + W[2] * 1.0f + W[17] * (-1.0f) + W[18] * o.internal_clm;
                singleton_oov_vecs[fs].push_back(std::move(o));
                span_opts[fs * S + fs] = &singleton_oov_vecs[fs];
            }
        }

        std::vector<float> fc(static_cast<size_t>(S) * S, -1e20f);
        for (int len = 1; len <= S; ++len) {
            for (int i = 0; i + len <= S; ++i) {
                int j = i + len - 1;
                float best = -1e20f;
                if (len <= MAX_PLEN && span_opts[i * S + j]) best = (*span_opts[i * S + j])[0].pre_score;
                for (int k = i; k < j; ++k) {
                    float c = fc[i * S + k] + fc[(k + 1) * S + j];
                    if (c > best) best = c;
                }
                fc[i * S + j] = best;
            }
        }
        auto calc_future = [&](const Cov& cov) -> float {
            float sum = 0.0f;
            int i = 0;
            while (i < S) {
                while (i < S && cov.get(i)) ++i;
                if (i >= S) break;
                int j = i;
                while (j + 1 < S && !cov.get(j + 1)) ++j;
                sum += fc[i * S + j];
                i = j + 1;
            }
            return sum;
        };

        std::vector<HypNode> nodes;
        nodes.reserve(static_cast<size_t>(S + 2) * stack_size);
        std::vector<std::vector<int>> stacks(S + 1);
        std::vector<float> stack_best_f(S + 1, -1e30f);
        std::vector<std::unordered_map<RecombKey, int, RecombHash>> stack_maps(S + 1);
        for (int c = 0; c <= S; ++c) stack_maps[c].reserve(stack_size * 2);

        {
            HypNode start;
            start.cov = Cov{};
            start.prev_fs = -1;
            start.prev_fe = -1;
            start.lm = lm.bos_state();
            if (use_clm) start.clm = clm.bos_state();
            start.best_g = 0.0f;
            start.h = calc_future(start.cov);
            start.best_f = start.best_g + start.h;
            nodes.push_back(std::move(start));
            stacks[0].push_back(0);
        }

        for (int c = 0; c < S; ++c) {
            auto& stk = stacks[c];
            if (stk.empty()) continue;
            if (static_cast<int>(stk.size()) > stack_size) {
                std::partial_sort(stk.begin(), stk.begin() + stack_size, stk.end(),
                                  [&](int a, int b) { return nodes[a].best_f > nodes[b].best_f; });
                stk.resize(stack_size);
            } else {
                std::sort(stk.begin(), stk.end(),
                          [&](int a, int b) { return nodes[a].best_f > nodes[b].best_f; });
            }
            float best_f_lim = (beam_thresh > 0.0f) ? (nodes[stk[0]].best_f - beam_thresh) : -1e30f;

            for (int nid : stk) {
                if (nodes[nid].best_f < best_f_lim) break;
                Cov cur_cov = nodes[nid].cov;
                int p_fs = nodes[nid].prev_fs;
                int p_fe = nodes[nid].prev_fe;
                LMState cur_lm = nodes[nid].lm;
                LMState cur_clm = nodes[nid].clm;
                float cur_g = nodes[nid].best_g;
                float p_next[4];
                std::memcpy(p_next, nodes[nid].prev_next_mslr, sizeof(p_next));

                int first_u = cur_cov.first_uncov(S);
                int fs_max = std::min(S - 1, first_u + dist_limit);

                for (int fs = first_u; fs <= fs_max; ++fs) {
                    if (cur_cov.get(fs)) continue;
                    if (fs != first_u && std::abs(p_fe + 1 - fs) > dist_limit) continue;
                    int fe_lim = std::min(S - 1, fs + MAX_PLEN - 1);
                    for (int fe = fs; fe <= fe_lim; ++fe) {
                        if (cur_cov.get(fe)) break;
                        const auto* opts = span_opts[fs * S + fe];
                        if (!opts) continue;
                        int nc = c + (fe - fs + 1);
                        Cov ncov = cur_cov;
                        ncov.set_span(fs, fe);
                        float h_val = calc_future(ncov);

                        int op = orient_prev(p_fs, p_fe, fs, fe);
                        int on = (p_fe >= 0) ? orient_next(p_fs, p_fe, fs, fe) : -1;
                        float dist_val = -static_cast<float>(std::abs(p_fe + 1 - fs));
                        float worst_nc = (beam_thresh > 0.0f && stack_best_f[nc] > -1e20f) ? (stack_best_f[nc] - beam_thresh) : -1e30f;

                        int max_o = static_cast<int>(opts->size());
                        for (int oi = 0; oi < max_o; ++oi) {
                            const auto& opt = (*opts)[oi];
                            if (beam_thresh > 0.0f && cur_g + opt.pre_score + h_val + W[3] * dist_val + 4.5f < worst_nc) break;

                            float d_lm = 0.0f;
                            LMState nlm = cur_lm;
                            for (uint32_t lw : opt.lm_words) {
                                LMState tmp;
                                d_lm += lm.score_step(nlm, lw, tmp);
                                nlm = tmp;
                            }
                            float d_clm = 0.0f;
                            LMState nclm = cur_clm;
                            if (use_clm) {
                                for (uint32_t cw : opt.clm_words) {
                                    LMState tmp;
                                    d_clm += clm.score_step(nclm, cw, tmp);
                                    nclm = tmp;
                                }
                            }
                            float df[NUM_FEATS];
                            std::memset(df, 0, sizeof(df));
                            df[0] = d_lm;
                            df[1] = static_cast<float>(opt.lm_words.size());
                            df[2] = 1.0f;
                            df[3] = dist_val;
                            df[4] = opt.feat[0];
                            df[5] = opt.feat[1];
                            df[6] = opt.feat[2];
                            df[7] = opt.feat[3];
                            df[8 + op] = opt.feat[4 + op];
                            if (on >= 0) df[12 + on] = p_next[on];
                            df[16] = opt.is_singleton ? -1.0f : 0.0f;
                            df[17] = opt.is_oov ? -1.0f : 0.0f;
                            df[18] = d_clm;
                            df[19] = opt.log_cnt;

                            float dg = 0.0f;
                            for (int f = 0; f < NUM_FEATS; ++f) dg += W[f] * df[f];
                            float ng = cur_g + dg;
                            float nf = ng + h_val;
                            if (beam_thresh > 0.0f && nf < worst_nc) continue;

                            RecombKey rk;
                            rk.cov = ncov;
                            rk.prev_fe = static_cast<int16_t>(fe);
                            rk.prev_fs = static_cast<int16_t>(fs);
                            rk.lm = nlm;
                            rk.clm_hash = use_clm ? hash_clm_tail(nclm) : 0u;

                            auto& smap = stack_maps[nc];
                            auto it = smap.find(rk);
                            Arc arc;
                            arc.prev_node = nid;
                            arc.opt = &opt;
                            arc.delta_score = dg;
                            std::memcpy(arc.delta_feat, df, sizeof(df));
                            arc.fs = static_cast<uint8_t>(fs);
                            arc.fe = static_cast<uint8_t>(fe);

                            if (it == smap.end()) {
                                int new_id = static_cast<int>(nodes.size());
                                HypNode hn;
                                hn.cov = ncov;
                                hn.prev_fs = static_cast<int16_t>(fs);
                                hn.prev_fe = static_cast<int16_t>(fe);
                                hn.lm = nlm;
                                hn.clm = nclm;
                                std::memcpy(hn.prev_next_mslr, opt.feat + 8, sizeof(hn.prev_next_mslr));
                                hn.best_g = ng;
                                hn.h = h_val;
                                hn.best_f = nf;
                                hn.best_arc = 0;
                                if (want_nbest > 1) hn.arcs.push_back(arc);
                                else { hn.arcs.resize(1); hn.arcs[0] = arc; }
                                nodes.push_back(std::move(hn));
                                stacks[nc].push_back(new_id);
                                if (nf > stack_best_f[nc]) stack_best_f[nc] = nf;
                                smap.emplace(rk, new_id);
                            } else {
                                int ex_id = it->second;
                                auto& ex = nodes[ex_id];
                                if (want_nbest > 1) {
                                    int aidx = static_cast<int>(ex.arcs.size());
                                    ex.arcs.push_back(arc);
                                    if (ng > ex.best_g) {
                                        ex.best_g = ng;
                                        ex.best_f = ng + ex.h;
                                        if (ex.best_f > stack_best_f[nc]) stack_best_f[nc] = ex.best_f;
                                        ex.best_arc = aidx;
                                        ex.clm = nclm;
                                        std::memcpy(ex.prev_next_mslr, opt.feat + 8, sizeof(ex.prev_next_mslr));
                                    }
                                } else {
                                    if (ng > ex.best_g) {
                                        ex.best_g = ng;
                                        ex.best_f = ng + ex.h;
                                        if (ex.best_f > stack_best_f[nc]) stack_best_f[nc] = ex.best_f;
                                        ex.arcs[0] = arc;
                                        ex.best_arc = 0;
                                        ex.clm = nclm;
                                        std::memcpy(ex.prev_next_mslr, opt.feat + 8, sizeof(ex.prev_next_mslr));
                                    }
                                }
                            }
                        }
                    }
                }
            }
            stack_maps[c].clear();
        }

        if (stacks[S].empty()) {
            std::string fb;
            for (size_t i = 0; i < raw_toks.size(); ++i) { if (i) fb.push_back(' '); fb += raw_toks[i]; }
            if (out_nb && out_sc) {
                std::array<float, NUM_FEATS> z{};
                z[1] = static_cast<float>(raw_toks.size());
                z[17] = -static_cast<float>(raw_toks.size());
                out_nb->push_back({fb, z});
                out_sc->push_back(0.0f);
                if (out_al) out_al->push_back("");
            }
            return fb;
        }

        int goal_id = static_cast<int>(nodes.size());
        HypNode goal;
        goal.best_g = -1e30f;
        for (int nid : stacks[S]) {
            const auto& nd = nodes[nid];
            LMState dummy;
            float eos_lm = lm.score_step(nd.lm, Vocab::EOS, dummy);
            float eos_clm = use_clm ? clm.score_step(nd.clm, Vocab::EOS, dummy) : 0.0f;
            int on_end = (nd.prev_fe == S - 1) ? 0 : 3;
            Arc a;
            a.prev_node = nid;
            a.opt = nullptr;
            std::memset(a.delta_feat, 0, sizeof(a.delta_feat));
            a.delta_feat[0] = eos_lm;
            a.delta_feat[12 + on_end] = nd.prev_next_mslr[on_end];
            a.delta_feat[18] = eos_clm;
            a.delta_score = W[0] * eos_lm + W[12 + on_end] * nd.prev_next_mslr[on_end] + W[18] * eos_clm;
            float tot = nd.best_g + a.delta_score;
            int aidx = static_cast<int>(goal.arcs.size());
            goal.arcs.push_back(a);
            if (tot > goal.best_g) {
                goal.best_g = tot;
                goal.best_arc = aidx;
            }
        }
        nodes.push_back(std::move(goal));

        auto opt_to_str = [&](const PhraseOpt* opt, std::vector<std::string>& out_w) {
            if (!opt) return;
            if (opt->is_oov) out_w.insert(out_w.end(), opt->out_strs.begin(), opt->out_strs.end());
            else for (uint32_t tid : opt->pt_tgt_ids) out_w.push_back(pt_tgt_v.id2str[tid]);
        };

        if (want_nbest <= 1) {
            std::vector<const PhraseOpt*> chain;
            int cur = goal_id;
            while (cur > 0) {
                const auto& a = nodes[cur].arcs[nodes[cur].best_arc];
                if (a.opt) chain.push_back(a.opt);
                cur = a.prev_node;
            }
            std::reverse(chain.begin(), chain.end());
            std::vector<std::string> words;
            for (const auto* o : chain) opt_to_str(o, words);
            std::string res;
            for (size_t i = 0; i < words.size(); ++i) { if (i) res.push_back(' '); res += words[i]; }
            return res;
        }

        struct PQItem {
            float est_total, g_suffix;
            int cur_node, chain_id;
            bool operator<(const PQItem& o) const { return est_total < o.est_total; }
        };
        struct ChainLink { int parent_link, node_id, arc_idx; };
        std::vector<ChainLink> pool;
        pool.reserve(want_nbest * 64);
        std::priority_queue<PQItem> pq;
        pq.push({nodes[goal_id].best_g, 0.0f, goal_id, -1});

        std::unordered_set<std::string> seen;
        seen.reserve(want_nbest * 2);
        int max_pops = want_nbest * 120 + 2000;
        int pops = 0;

        while (!pq.empty() && static_cast<int>(out_nb->size()) < want_nbest && pops < max_pops) {
            PQItem top = pq.top(); pq.pop();
            ++pops;
            if (top.cur_node == 0) {
                std::vector<const PhraseOpt*> opts_seq;
                std::vector<std::pair<int, int>> span_seq;
                std::array<float, NUM_FEATS> fsum{};
                int cid = top.chain_id;
                while (cid >= 0) {
                    const auto& cl = pool[cid];
                    const auto& arc = nodes[cl.node_id].arcs[cl.arc_idx];
                    if (arc.opt) {
                        opts_seq.push_back(arc.opt);
                        span_seq.emplace_back(arc.fs, arc.fe);
                    }
                    for (int f = 0; f < NUM_FEATS; ++f) fsum[f] += arc.delta_feat[f];
                    cid = cl.parent_link;
                }
                std::vector<std::string> words;
                for (const auto* o : opts_seq) opt_to_str(o, words);
                std::string str;
                for (size_t i = 0; i < words.size(); ++i) { if (i) str.push_back(' '); str += words[i]; }
                if (str.empty()) continue;
                if (seen.insert(str).second) {
                    out_nb->push_back({str, fsum});
                    out_sc->push_back(top.g_suffix);
                    if (out_al) {
                        std::string al;
                        int e_off = 0;
                        for (size_t oi = 0; oi < opts_seq.size(); ++oi) {
                            const PhraseOpt* o = opts_seq[oi];
                            int fs = span_seq[oi].first, fe = span_seq[oi].second;
                            int el = static_cast<int>(o->lm_words.size());
                            if (o->is_oov) {
                                if (!al.empty()) al.push_back(' ');
                                al += std::to_string(fs) + "-" + std::to_string(e_off);
                            } else {
                                int fl = fe - fs + 1;
                                for (int jj = 0; jj < fl; ++jj) {
                                    for (int ii = 0; ii < el; ++ii) {
                                        if ((o->aln_mask >> (jj * MAX_PLEN + ii)) & 1ULL) {
                                            if (!al.empty()) al.push_back(' ');
                                            al += std::to_string(fs + jj) + "-" + std::to_string(e_off + ii);
                                        }
                                    }
                                }
                            }
                            e_off += el;
                        }
                        out_al->push_back(std::move(al));
                    }
                }
                continue;
            }
            const auto& arcs = nodes[top.cur_node].arcs;
            for (size_t ai = 0; ai < arcs.size(); ++ai) {
                const auto& a = arcs[ai];
                float ng_suf = top.g_suffix + a.delta_score;
                float nest = ng_suf + nodes[a.prev_node].best_g;
                int ncid = static_cast<int>(pool.size());
                pool.push_back({top.chain_id, top.cur_node, static_cast<int>(ai)});
                pq.push({nest, ng_suf, a.prev_node, ncid});
            }
            if (pq.size() > 60000) {
                std::vector<PQItem> tmp; tmp.reserve(15000);
                for (int i = 0; i < 15000 && !pq.empty(); ++i) { tmp.push_back(pq.top()); pq.pop(); }
                pq = std::priority_queue<PQItem>();
                for (auto& it : tmp) pq.push(std::move(it));
            }
        }
        if (out_nb->empty()) {
            std::vector<const PhraseOpt*> chain;
            std::array<float, NUM_FEATS> fsum{};
            int cur = goal_id;
            while (cur > 0) {
                const auto& a = nodes[cur].arcs[nodes[cur].best_arc];
                if (a.opt) chain.push_back(a.opt);
                for (int f = 0; f < NUM_FEATS; ++f) fsum[f] += a.delta_feat[f];
                cur = a.prev_node;
            }
            std::reverse(chain.begin(), chain.end());
            std::vector<std::string> words;
            for (const auto* o : chain) opt_to_str(o, words);
            std::string str;
            for (size_t i = 0; i < words.size(); ++i) { if (i) str.push_back(' '); str += words[i]; }
            out_nb->push_back({str, fsum});
            out_sc->push_back(nodes[goal_id].best_g);
            if (out_al) out_al->push_back("");
        }
        return (*out_nb)[0].first;
    };

    parallel_for_dynamic(raw_inputs.size(), num_threads, [&](size_t idx, int) {
        const auto& rt = raw_inputs[idx];
        const auto& si = src_ids[idx];
        if (rt.size() <= 200) {
            out_lines[idx] = decode_chunk(rt, si, nbest,
                                          nbest_res.empty() ? nullptr : &nbest_res[idx],
                                          nbest_scores.empty() ? nullptr : &nbest_scores[idx],
                                          nbest_alns.empty() ? nullptr : &nbest_alns[idx]);
        } else {
            std::string joined;
            for (size_t s = 0; s < rt.size(); s += 160) {
                size_t e = std::min(rt.size(), s + 160);
                std::vector<std::string> sub_r(rt.begin() + s, rt.begin() + e);
                std::vector<uint32_t> sub_i(si.begin() + s, si.begin() + e);
                std::string part = decode_chunk(sub_r, sub_i, 1, nullptr, nullptr, nullptr);
                if (!joined.empty() && !part.empty()) joined.push_back(' ');
                joined += part;
            }
            out_lines[idx] = joined;
            if (!nbest_res.empty()) {
                std::array<float, NUM_FEATS> z{};
                nbest_res[idx].push_back({joined, z});
                nbest_scores[idx].push_back(0.0f);
                if (!nbest_alns.empty()) nbest_alns[idx].push_back("");
            }
        }
    }, 16);

    {
        std::ofstream out(out_path);
        for (const auto& l : out_lines) out << (l.empty() ? "." : l) << '\n';
    }
    if (!nbest_out.empty() && nbest > 0) {
        std::ofstream nb(nbest_out);
        nb << std::setprecision(6);
        for (size_t idx = 0; idx < nbest_res.size(); ++idx) {
            for (size_t j = 0; j < nbest_res[idx].size(); ++j) {
                nb << idx << " ||| " << nbest_res[idx][j].first << " ||| ";
                const auto& fv = nbest_res[idx][j].second;
                for (int f = 0; f < NUM_FEATS; ++f) { if (f) nb << ' '; nb << fv[f]; }
                nb << " ||| " << nbest_scores[idx][j] << '\n';
            }
        }
        if (!nbest_aln_out.empty()) {
            std::ofstream oa(nbest_aln_out);
            for (size_t idx = 0; idx < nbest_alns.size(); ++idx) {
                for (size_t j = 0; j < nbest_alns[idx].size(); ++j) oa << nbest_alns[idx][j] << '\n';
            }
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    std::cerr << "[pb_v2] Decoded " << raw_inputs.size() << " sents in "
              << std::chrono::duration<double>(t1 - t_load).count()
              << "s (total " << std::chrono::duration<double>(t1 - t0).count() << "s)\n";
    return 0;
}
