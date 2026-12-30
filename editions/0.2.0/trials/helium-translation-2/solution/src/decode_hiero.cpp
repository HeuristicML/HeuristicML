#include "hiero_common.hpp"
#include "lm_reader.hpp"
#include <omp.h>
#include <chrono>
#include <functional>
#include <iomanip>
#include <queue>
#include <set>
#include <unordered_set>

using namespace smt;

static constexpr int H_FEATS = 14;
// 0: lm5
// 1: word_penalty
// 2: rule_penalty (X rules)
// 3: glue_penalty (S -> S X)
// 4: tm_fe
// 5: tm_ef
// 6: lex_fe
// 7: lex_ef
// 8: rare1
// 9: rare2
// 10: oov
// 11: swap_2nt
// 12: mono_2nt
// 13: has_nt

struct HFeat {
    float f[H_FEATS];
    HFeat() { std::memset(f, 0, sizeof(f)); }
    inline void add(const HFeat& o) { for (int i = 0; i < H_FEATS; ++i) f[i] += o.f[i]; }
    inline float dot(const float* w) const {
        float s = 0.0f;
        for (int i = 0; i < H_FEATS; ++i) s += f[i] * w[i];
        return s;
    }
};

struct LMState {
    uint32_t left[4];
    uint32_t right[4];
    float left_old_lp[4]; // exact truncated LM score paid for left[k]
    uint8_t left_len = 0;
    uint8_t right_len = 0;
    uint8_t is_short = 1; // 1 if total yield length < order-1
    uint64_t hash = 0;

    void finalize() {
        uint64_t h = splitmix64((left_len << 8) | (right_len << 1) | is_short);
        for (int i = 0; i < left_len; ++i) h = splitmix64(h ^ left[i]);
        for (int i = 0; i < right_len; ++i) h = splitmix64(h ^ (right[i] + 0x9e3779b9ULL));
        hash = h;
    }
    bool operator==(const LMState& o) const {
        if (hash != o.hash || left_len != o.left_len || right_len != o.right_len || is_short != o.is_short) return false;
        for (int i = 0; i < left_len; ++i) if (left[i] != o.left[i]) return false;
        for (int i = 0; i < right_len; ++i) if (right[i] != o.right[i]) return false;
        return true;
    }
};
struct LMStateHash { size_t operator()(const LMState& s) const { return static_cast<size_t>(s.hash); } };

struct HEdge {
    int c1 = -1;        // node id of NT1 (or S in glue)
    int c2 = -1;        // node id of NT2 (or X in glue)
    int rule_key = -1;  // grammar key index (-1=glue, -2=oov/backoff, -3=final EOS)
    int rule_ent = -1;  // entry offset inside grammar entries (or index into cell oov_cands)
    bool is_glue = false;
    bool is_eos = false;
    float edge_score = 0.0f; // delta score (rule + lm_delta, excluding c1/c2 total scores)
    HFeat edge_feats;
};

struct HNode {
    LMState st;
    float best_score = NEG_INF;
    int best_edge = -1;
    std::vector<int> in_edges;
};

struct RuleCand {
    // Packed local rule info for OOV/backoff candidates (cell len 1)
    std::vector<uint32_t> lm_words;
    std::vector<uint32_t> out_ids;
    float lp_fe, lp_ef, ll_fe, ll_ef, oov_flag;
};

struct BackoffEntry {
    std::vector<std::string> toks;
    float lp_fe, lp_ef, ll_fe, ll_ef, oov_flag;
};

static std::unordered_map<std::string, std::vector<BackoffEntry>> load_backoff(const std::string& p) {
    std::unordered_map<std::string, std::vector<BackoffEntry>> mp;
    if (p.empty()) return mp;
    std::ifstream ifs(p);
    std::string line;
    while (std::getline(ifs, line)) {
        size_t p1 = line.find(" ||| ");
        if (p1 == std::string::npos) continue;
        size_t p2 = line.find(" ||| ", p1 + 5);
        if (p2 == std::string::npos) continue;
        BackoffEntry be;
        split_ws(line.substr(p1 + 5, p2 - p1 - 5), be.toks);
        if (be.toks.empty()) continue;
        std::stringstream ss(line.substr(p2 + 5));
        be.lp_fe = -2; be.lp_ef = -2; be.ll_fe = -2; be.ll_ef = -2; be.oov_flag = 0;
        ss >> be.lp_fe >> be.lp_ef >> be.ll_fe >> be.ll_ef >> be.oov_flag;
        mp[line.substr(0, p1)].push_back(std::move(be));
    }
    return mp;
}

int main(int argc, char** argv) {
    std::string gr_path, lm_path, input_path, out_1best, out_nbest, backoff_path, weights_str, weights_file;
    std::vector<std::string> extra_filter_inputs;
    int pop_limit = 120, max_span = 10, ttable_limit = 20, nbest = 1, threads = 4, max_in_edges = 10;
    float weights[H_FEATS] = {
        0.50f,  // 0: lm5
        1.10f,  // 1: wp
        -0.30f, // 2: rule_pen
        -0.60f, // 3: glue_pen
        0.40f,  // 4: tm_fe
        0.25f,  // 5: tm_ef
        0.05f,  // 6: lex_fe
        0.30f,  // 7: lex_ef
        -1.50f, // 8: rare1
        -0.25f, // 9: rare2
        -4.50f, // 10: oov
        0.05f,  // 11: swap_2nt
        0.05f,  // 12: mono_2nt
        -0.10f  // 13: has_nt
    };

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() { return std::string(argv[++i]); };
        if (a == "--grammar") gr_path = next();
        else if (a == "--lm") lm_path = next();
        else if (a == "--input") input_path = next();
        else if (a == "--filter-extra") extra_filter_inputs.push_back(next());
        else if (a == "--out") out_1best = next();
        else if (a == "--out-nbest") out_nbest = next();
        else if (a == "--backoff") backoff_path = next();
        else if (a == "--weights") weights_str = next();
        else if (a == "--weights-file") weights_file = next();
        else if (a == "--pop-limit") pop_limit = std::stoi(next());
        else if (a == "--max-span") max_span = std::stoi(next());
        else if (a == "--ttable-limit") ttable_limit = std::stoi(next());
        else if (a == "--nbest") nbest = std::stoi(next());
        else if (a == "--max-in-edges") max_in_edges = std::stoi(next());
        else if (a == "--threads") threads = std::stoi(next());
        else { std::cerr << "Unknown flag: " << a << "\n"; return 1; }
    }
    if (!weights_file.empty()) {
        std::ifstream ifs(weights_file);
        std::getline(ifs, weights_str);
    }
    if (!weights_str.empty()) {
        std::stringstream ss(weights_str);
        std::string tok; int k = 0;
        while (std::getline(ss, tok, ',') && k < H_FEATS) weights[k++] = std::stof(tok);
        if (k < H_FEATS) {
            std::stringstream ss2(weights_str); k = 0;
            while (ss2 >> tok && k < H_FEATS) weights[k++] = std::stof(tok);
        }
    }
    omp_set_num_threads(threads);

    auto t0 = std::chrono::steady_clock::now();
    MKNLM lm;
    lm.load(lm_path);
    int lm_ctx_max = std::min(4, std::max(0, lm.order - 1));

    // Read input sentences first so we can filter grammar trie to active vocabulary only!
    std::vector<std::vector<std::string>> raw_inputs;
    std::unordered_set<std::string> active_str;
    auto collect_words = [&](const std::string& p, bool store) {
        std::ifstream ifs(p);
        if (!ifs) { std::cerr << "Error opening " << p << "\n"; std::exit(1); }
        std::string line;
        while (std::getline(ifs, line)) {
            std::vector<std::string> toks;
            split_ws(line, toks);
            for (const auto& t : toks) active_str.insert(t);
            if (store) raw_inputs.push_back(std::move(toks));
        }
    };
    collect_words(input_path, true);
    for (const auto& ep : extra_filter_inputs) collect_words(ep, false);

    // Load filtered grammar (only rules whose source terminals all appear in active_str!)
    HieroGrammar gr;
    {
        std::ifstream ifs(gr_path, std::ios::binary);
        if (!ifs) { std::cerr << "Error reading grammar: " << gr_path << "\n"; return 1; }
        uint32_t magic = 0;
        ifs.read(reinterpret_cast<char*>(&magic), sizeof(magic));
        if (magic != 0x48494531U) { std::cerr << "Bad grammar magic\n"; return 1; }
        ifs.read(reinterpret_cast<char*>(&gr.max_span), sizeof(gr.max_span));
        gr.src_vocab.load(ifs);
        gr.tgt_vocab.load(ifs);
        std::vector<uint8_t> ok_src(gr.src_vocab.size(), 0);
        for (const auto& s : active_str) {
            uint32_t id = gr.src_vocab.get(s);
            if (id != UNK_ID) ok_src[id] = 1;
        }
        std::vector<uint32_t> sp, tp;
        std::vector<HRuleEntry> ents;
        std::vector<HRuleSrcKey> keys;
        auto rv = [&](auto& v) {
            uint64_t n = 0;
            ifs.read(reinterpret_cast<char*>(&n), sizeof(n));
            v.resize(n);
            if (n) ifs.read(reinterpret_cast<char*>(v.data()), n * sizeof(v[0]));
        };
        rv(sp); rv(tp); rv(ents); rv(keys);

        for (const auto& k : keys) {
            bool keep = true;
            for (int i = 0; i < k.src_len; ++i) {
                uint32_t tok = sp[k.src_off + i];
                if (!is_nt(tok) && (tok >= ok_src.size() || !ok_src[tok])) { keep = false; break; }
            }
            if (!keep) continue;
            HRuleSrcKey nk = k;
            nk.src_off = static_cast<uint32_t>(gr.src_pool.size());
            for (int i = 0; i < k.src_len; ++i) gr.src_pool.push_back(sp[k.src_off + i]);
            nk.ent_off = static_cast<uint32_t>(gr.entries.size());
            uint32_t cnt = std::min<uint32_t>(k.ent_end - k.ent_off, static_cast<uint32_t>(ttable_limit));
            for (uint32_t e = k.ent_off; e < k.ent_off + cnt; ++e) {
                HRuleEntry ne = ents[e];
                ne.tgt_off = static_cast<uint32_t>(gr.tgt_pool.size());
                for (int j = 0; j < ne.tgt_len; ++j) gr.tgt_pool.push_back(tp[ents[e].tgt_off + j]);
                gr.entries.push_back(ne);
            }
            nk.ent_end = static_cast<uint32_t>(gr.entries.size());
            if (nk.ent_end > nk.ent_off) gr.keys.push_back(nk);
        }
    }
    gr.build_trie();
    auto backoff = load_backoff(backoff_path);

    std::vector<uint32_t> gr2lm(gr.tgt_vocab.size(), UNK_ID);
    for (uint32_t id = 0; id < static_cast<uint32_t>(gr.tgt_vocab.size()); ++id) {
        gr2lm[id] = lm.vocab.get(gr.tgt_vocab.id2tok[id]);
    }

    size_t N = raw_inputs.size();
    std::cerr << std::fixed << std::setprecision(2)
              << "Filtered Hiero grammar: keys=" << gr.keys.size() << " rules=" << gr.entries.size()
              << " trie_nodes=" << gr.trie.size()
              << " in " << std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() << "s\n";

    std::vector<std::string> res_1best(N);
    std::vector<std::string> res_nbest(out_nbest.empty() ? 0 : N);
    uint64_t tot_oov = 0, tot_tok = 0, tot_tgt = 0;
    auto t_dec = std::chrono::steady_clock::now();

    #pragma omp parallel for schedule(dynamic, 4) reduction(+:tot_oov,tot_tok,tot_tgt)
    for (size_t sid = 0; sid < N; ++sid) {
        const auto& src_toks = raw_inputs[sid];
        int J = static_cast<int>(src_toks.size());
        if (J == 0) {
            res_1best[sid] = ".";
            if (!out_nbest.empty()) res_nbest[sid] = std::to_string(sid) + " ||| . ||| 0 0 0 0 0 0 0 0 0 0 0 0 0 0 ||| 0\n";
            continue;
        }
        tot_tok += J;
        std::vector<uint32_t> src_ids(J);
        for (int j = 0; j < J; ++j) src_ids[j] = gr.src_vocab.get(src_toks[j]);

        // Local output string table
        std::vector<std::string> local_str;
        std::unordered_map<std::string, uint32_t> local_id;
        auto intern = [&](const std::string& s) -> uint32_t {
            auto it = local_id.find(s);
            if (it != local_id.end()) return it->second;
            uint32_t id = static_cast<uint32_t>(local_str.size());
            local_str.push_back(s);
            local_id[s] = id;
            return id;
        };

        // Precompute exact rule-only (non-LM-boundary) heuristic score for every entry in active cells?
        // Just compute quickly inside cube-pruning!
        auto score_rule_base = [&](const HRuleEntry& re) -> float {
            int t_terms = 0;
            float ilm = 0.0f;
            uint32_t tmp_ctx[4]; int tc = 0;
            for (int k = 0; k < re.tgt_len; ++k) {
                uint32_t tok = gr.tgt_pool[re.tgt_off + k];
                if (is_nt(tok)) { tc = 0; continue; }
                uint32_t lw = gr2lm[tok];
                ilm += lm.score(lw, tmp_ctx, tc);
                if (tc < lm_ctx_max) tmp_ctx[tc++] = lw;
                else { for (int z = 0; z < lm_ctx_max - 1; ++z) tmp_ctx[z] = tmp_ctx[z + 1]; tmp_ctx[lm_ctx_max - 1] = lw; }
                ++t_terms;
            }
            return weights[0] * ilm + weights[1] * t_terms +
                   weights[2] * 1.0f +
                   weights[4] * re.log_p_fe +
                   weights[5] * re.log_p_ef +
                   weights[6] * re.log_lex_fe +
                   weights[7] * re.log_lex_ef +
                   weights[8] * ((re.flags & 1) ? 1.0f : 0.0f) +
                   weights[9] * ((re.flags & 2) ? 1.0f : 0.0f) +
                   weights[11] * ((re.flags & 4) ? 1.0f : 0.0f) +
                   weights[12] * ((re.flags & 8) ? 1.0f : 0.0f) +
                   weights[13] * ((re.flags & 16) ? 1.0f : 0.0f);
        };

        // Hypergraph storage for this sentence
        std::vector<HNode> nodes;
        std::vector<HEdge> edges;
        nodes.reserve(J * max_span * 16);
        edges.reserve(J * max_span * 64);

        // Chart X[i][j] (0 <= i < j <= J, j - i <= max_span) stores sorted node IDs (best first!)
        std::vector<std::vector<int>> X(static_cast<size_t>(J + 1) * (J + 1));
        auto cell = [&](int i, int j) -> std::vector<int>& { return X[i * (J + 1) + j]; };
        std::vector<std::vector<RuleCand>> oov_cands(J);

        // Helper: combine sequence of terminals + optional children c1, c2 -> (new LMState, lm_delta, n_tgt_terms)
        auto combine_lm = [&](const uint32_t* rhs, int rlen, bool is_gr_tok,
                              int c1_id, int c2_id, bool start_with_bos,
                              LMState& out_st, float& out_lm_delta, int& out_terms) {
            uint32_t full_left[4]; int fl_n = 0;
            uint32_t ctx[8]; int clen = 0;
            bool short_flag = true;
            float lm_delta = 0.0f;
            out_terms = 0;

            auto push_ctx = [&](uint32_t w) {
                if (clen < 8) ctx[clen++] = w;
                else {
                    for (int k = 0; k < 7; ++k) ctx[k] = ctx[k + 1];
                    ctx[7] = w;
                }
            };

            if (start_with_bos) {
                push_ctx(BOS_ID);
            }

            for (int p = 0; p < rlen; ++p) {
                uint32_t tok = rhs[p];
                if (is_gr_tok && (tok == NT1_ID || tok == NT2_ID)) {
                    const HNode& ch = nodes[(tok == NT1_ID) ? c1_id : c2_id];
                    const LMState& cst = ch.st;
                    for (int k = 0; k < cst.left_len; ++k) {
                        uint32_t w = cst.left[k];
                        int u_ = std::min(clen, lm_ctx_max); float nlp = lm.score(w, ctx + (clen - u_), u_);
                        lm_delta += (nlp - cst.left_old_lp[k]);
                        if (fl_n < lm_ctx_max) {
                            out_st.left[fl_n] = w;
                            out_st.left_old_lp[fl_n] = start_with_bos ? nlp : lm.score(w, full_left, fl_n);
                            full_left[fl_n] = w;
                            ++fl_n;
                        }
                        push_ctx(w);
                    }
                    if (!cst.is_short) {
                        short_flag = false;
                        // Replace ctx with child's right boundary
                        clen = 0;
                        for (int k = 0; k < cst.right_len; ++k) push_ctx(cst.right[k]);
                    }
                } else {
                    uint32_t w = is_gr_tok ? gr2lm[tok] : tok;
                    ++out_terms;
                    int u_ = std::min(clen, lm_ctx_max); float nlp = lm.score(w, ctx + (clen - u_), u_);
                    lm_delta += nlp;
                    if (fl_n < lm_ctx_max) {
                        out_st.left[fl_n] = w;
                        out_st.left_old_lp[fl_n] = start_with_bos ? nlp : lm.score(w, full_left, fl_n);
                        full_left[fl_n] = w;
                        ++fl_n;
                    }
                    push_ctx(w);
                }
            }
            if (!start_with_bos) {
                // Ensure out_st.left_old_lp accurately reflects score of left[k] conditioned ONLY on left[0..k-1]
                // Already exact above!
            }
            out_st.left_len = static_cast<uint8_t>(fl_n);
            out_st.is_short = (short_flag && clen < lm_ctx_max) ? 1 : 0;
            int rl = std::min(clen, lm_ctx_max);
            out_st.right_len = static_cast<uint8_t>(rl);
            for (int k = 0; k < rl; ++k) out_st.right[k] = ctx[clen - rl + k];
            out_st.finalize();
            out_lm_delta = lm_delta;
        };

        auto add_edge_to_map = [&](std::unordered_map<LMState, int, LMStateHash>& cmap,
                                   const LMState& st, const HEdge& ed, float tot_score) {
            auto it = cmap.find(st);
            if (it == cmap.end()) {
                int eid = static_cast<int>(edges.size());
                edges.push_back(ed);
                int nid = static_cast<int>(nodes.size());
                HNode nn;
                nn.st = st;
                nn.best_score = tot_score;
                nn.best_edge = eid;
                if (nbest > 1) nn.in_edges.push_back(eid);
                nodes.push_back(std::move(nn));
                cmap[st] = nid;
            } else {
                int nid = it->second;
                HNode& nn = nodes[nid];
                if (tot_score > nn.best_score || nbest > 1) {
                    int eid = static_cast<int>(edges.size());
                    edges.push_back(ed);
                    if (tot_score > nn.best_score) {
                        nn.best_score = tot_score;
                        nn.best_edge = eid;
                    }
                    if (nbest > 1) {
                        if (static_cast<int>(nn.in_edges.size()) < max_in_edges) {
                            nn.in_edges.push_back(eid);
                        } else {
                            int wi = 0;
                            auto escore = [&](int eidx) {
                                const HEdge& q = edges[eidx];
                                return q.edge_score + (q.c1 >= 0 ? nodes[q.c1].best_score : 0.0f) + (q.c2 >= 0 ? nodes[q.c2].best_score : 0.0f);
                            };
                            float wsc = escore(nn.in_edges[0]);
                            for (int q = 1; q < static_cast<int>(nn.in_edges.size()); ++q) {
                                float sq = escore(nn.in_edges[q]);
                                if (sq < wsc) { wsc = sq; wi = q; }
                            }
                            if (tot_score > wsc) nn.in_edges[wi] = eid;
                        }
                    }
                }
            }
        };

        // Match grammar rules spanning [i, j) via trie DFS
        struct MatchedRule {
            uint32_t key_idx;
            int s1_l, s1_r;
            int s2_l, s2_r;
        };

        // Bottom-up CKY+ over span lengths 1 .. min(J, max_span)
        for (int len = 1; len <= std::min(J, max_span); ++len) {
            for (int i = 0; i + len <= J; ++i) {
                int j = i + len;
                std::vector<MatchedRule> matched;
                int nt_pos[2][2];

                std::function<void(uint32_t, int, int)> dfs = [&](uint32_t tnode, int pos, int n_nt) {
                    if (pos == j) {
                        uint32_t ki = gr.trie[tnode].key_idx;
                        if (ki != UINT32_MAX) {
                            MatchedRule mr;
                            mr.key_idx = ki;
                            mr.s1_l = (n_nt >= 1) ? nt_pos[0][0] : -1;
                            mr.s1_r = (n_nt >= 1) ? nt_pos[0][1] : -1;
                            mr.s2_l = (n_nt >= 2) ? nt_pos[1][0] : -1;
                            mr.s2_r = (n_nt >= 2) ? nt_pos[1][1] : -1;
                            matched.push_back(mr);
                        }
                        return;
                    }
                    // 1. Terminal transition
                    if (src_ids[pos] != UNK_ID) {
                        uint32_t nxt = gr.step_term(tnode, src_ids[pos]);
                        if (nxt != UINT32_MAX) dfs(nxt, pos + 1, n_nt);
                    }
                    // 2. NT transition (max 2 NTs, cannot cover the entire cell [i, j)!)
                    uint32_t nt_nxt = gr.trie[tnode].nt_child;
                    if (nt_nxt != UINT32_MAX && n_nt < 2) {
                        int k_lim = (pos == i) ? (j - 1) : j;
                        for (int k = pos + 1; k <= k_lim; ++k) {
                            if (cell(pos, k).empty()) continue;
                            nt_pos[n_nt][0] = pos;
                            nt_pos[n_nt][1] = k;
                            dfs(nt_nxt, k, n_nt + 1);
                        }
                    }
                };
                dfs(0, i, 0);

                std::unordered_map<LMState, int, LMStateHash> cmap;

                if (!matched.empty()) {
                    // Cube Pruning (Huang & Chiang 2007)!
                    struct CubeItem {
                        float est_score;
                        int mi; // index into matched
                        int ri; // index into rule entries
                        int r1; // rank in sub1
                        int r2; // rank in sub2
                        bool operator<(const CubeItem& o) const { return est_score < o.est_score; }
                    };
                    // Precompute entry scores for each matched rule group (sorted)
                    struct GroupMeta {
                        std::vector<std::pair<float, int>> sorted_ents; // (base_score, ent_idx)
                    };
                    std::vector<GroupMeta> gmeta(matched.size());
                    std::priority_queue<CubeItem> pq;
                    std::set<std::tuple<int, int, int, int>> visited;

                    auto item_est = [&](int mi, int ri, int r1, int r2) -> float {
                        float sc = gmeta[mi].sorted_ents[ri].first;
                        const auto& mr = matched[mi];
                        if (mr.s1_l >= 0) sc += nodes[cell(mr.s1_l, mr.s1_r)[r1]].best_score;
                        if (mr.s2_l >= 0) sc += nodes[cell(mr.s2_l, mr.s2_r)[r2]].best_score;
                        return sc;
                    };

                    for (int mi = 0; mi < static_cast<int>(matched.size()); ++mi) {
                        const auto& mr = matched[mi];
                        const auto& k = gr.keys[mr.key_idx];
                        auto& se = gmeta[mi].sorted_ents;
                        se.reserve(k.ent_end - k.ent_off);
                        for (uint32_t ei = k.ent_off; ei < k.ent_end; ++ei) {
                            se.emplace_back(score_rule_base(gr.entries[ei]), static_cast<int>(ei));
                        }
                        std::sort(se.begin(), se.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
                        if (!se.empty()) {
                            pq.push({item_est(mi, 0, 0, 0), mi, 0, 0, 0});
                            visited.insert({mi, 0, 0, 0});
                        }
                    }

                    int popped = 0;
                    int lim = (len == 1) ? std::max(pop_limit, 40) : pop_limit;
                    // Also allow a little extra exploration beyond pop_limit to fill unique states
                    while (!pq.empty() && popped < lim) {
                        CubeItem it = pq.top(); pq.pop();
                        ++popped;
                        const auto& mr = matched[it.mi];
                        int ei = gmeta[it.mi].sorted_ents[it.ri].second;
                        const HRuleEntry& re = gr.entries[ei];
                        int c1 = (mr.s1_l >= 0) ? cell(mr.s1_l, mr.s1_r)[it.r1] : -1;
                        int c2 = (mr.s2_l >= 0) ? cell(mr.s2_l, mr.s2_r)[it.r2] : -1;

                        LMState nst; float lm_delta = 0.0f; int n_terms = 0;
                        combine_lm(gr.tgt_pool.data() + re.tgt_off, re.tgt_len, true, c1, c2, false, nst, lm_delta, n_terms);

                        HEdge ed;
                        ed.c1 = c1; ed.c2 = c2;
                        ed.rule_key = static_cast<int>(mr.key_idx);
                        ed.rule_ent = ei;
                        ed.edge_feats.f[0] = lm_delta;
                        ed.edge_feats.f[1] = static_cast<float>(n_terms);
                        ed.edge_feats.f[2] = 1.0f;
                        ed.edge_feats.f[4] = re.log_p_fe;
                        ed.edge_feats.f[5] = re.log_p_ef;
                        ed.edge_feats.f[6] = re.log_lex_fe;
                        ed.edge_feats.f[7] = re.log_lex_ef;
                        ed.edge_feats.f[8] = (re.flags & 1) ? 1.0f : 0.0f;
                        ed.edge_feats.f[9] = (re.flags & 2) ? 1.0f : 0.0f;
                        ed.edge_feats.f[11] = (re.flags & 4) ? 1.0f : 0.0f;
                        ed.edge_feats.f[12] = (re.flags & 8) ? 1.0f : 0.0f;
                        ed.edge_feats.f[13] = (re.flags & 16) ? 1.0f : 0.0f;
                        ed.edge_score = ed.edge_feats.dot(weights);
                        float tot_sc = ed.edge_score + (c1 >= 0 ? nodes[c1].best_score : 0.0f) + (c2 >= 0 ? nodes[c2].best_score : 0.0f);
                        add_edge_to_map(cmap, nst, ed, tot_sc);

                        // Push neighbors in cube!
                        auto push_nb = [&](int nri, int nr1, int nr2) {
                            if (nri >= static_cast<int>(gmeta[it.mi].sorted_ents.size())) return;
                            if (mr.s1_l >= 0 && nr1 >= static_cast<int>(cell(mr.s1_l, mr.s1_r).size())) return;
                            if (mr.s2_l >= 0 && nr2 >= static_cast<int>(cell(mr.s2_l, mr.s2_r).size())) return;
                            if (visited.insert({it.mi, nri, nr1, nr2}).second) {
                                pq.push({item_est(it.mi, nri, nr1, nr2), it.mi, nri, nr1, nr2});
                            }
                        };
                        push_nb(it.ri + 1, it.r1, it.r2);
                        if (mr.s1_l >= 0) push_nb(it.ri, it.r1 + 1, it.r2);
                        if (mr.s2_l >= 0) push_nb(it.ri, it.r1, it.r2 + 1);
                    }
                }

                // Length-1 OOV / Backoff fallback
                if (len == 1 && cmap.empty()) {
                    ++tot_oov;
                    auto& oc = oov_cands[i];
                    auto bit = backoff.find(src_toks[i]);
                    if (bit != backoff.end()) {
                        for (const auto& be : bit->second) {
                            RuleCand rc;
                            for (const auto& t : be.toks) {
                                rc.lm_words.push_back(lm.vocab.get(t));
                                rc.out_ids.push_back(intern(t));
                            }
                            rc.lp_fe = be.lp_fe; rc.lp_ef = be.lp_ef;
                            rc.ll_fe = be.ll_fe; rc.ll_ef = be.ll_ef;
                            rc.oov_flag = be.oov_flag;
                            oc.push_back(std::move(rc));
                        }
                    }
                    // Copy pass-through
                    {
                        RuleCand rc;
                        rc.lm_words.push_back(lm.vocab.get(src_toks[i]));
                        rc.out_ids.push_back(intern(src_toks[i]));
                        rc.lp_fe = 0; rc.lp_ef = 0; rc.ll_fe = 0; rc.ll_ef = 0; rc.oov_flag = 1.0f;
                        oc.push_back(std::move(rc));
                    }
                    for (int ci = 0; ci < static_cast<int>(oc.size()); ++ci) {
                        const auto& rc = oc[ci];
                        LMState nst; float lm_delta = 0.0f; int n_terms = 0;
                        combine_lm(rc.lm_words.data(), static_cast<int>(rc.lm_words.size()), false, -1, -1, false, nst, lm_delta, n_terms);
                        HEdge ed;
                        ed.rule_key = -10 - i; ed.rule_ent = ci;
                        ed.edge_feats.f[0] = lm_delta;
                        ed.edge_feats.f[1] = static_cast<float>(n_terms);
                        ed.edge_feats.f[2] = 1.0f;
                        ed.edge_feats.f[4] = rc.lp_fe;
                        ed.edge_feats.f[5] = rc.lp_ef;
                        ed.edge_feats.f[6] = rc.ll_fe;
                        ed.edge_feats.f[7] = rc.ll_ef;
                        ed.edge_feats.f[10] = rc.oov_flag;
                        ed.edge_score = ed.edge_feats.dot(weights);
                        add_edge_to_map(cmap, nst, ed, ed.edge_score);
                    }
                }

                // Finalize cell X[i, j]: sort descending by best_score and cap at pop_limit
                auto& cv = cell(i, j);
                cv.reserve(cmap.size());
                for (const auto& kv : cmap) cv.push_back(kv.second);
                std::sort(cv.begin(), cv.end(), [&](int a, int b) { return nodes[a].best_score > nodes[b].best_score; });
                if (static_cast<int>(cv.size()) > pop_limit) cv.resize(pop_limit);
            }
        }

        // Glue rules: S[0..j] built monotonically from S[0..k] + X[k..j], with BOS anchored at start!
        std::vector<std::vector<int>> S_chart(J + 1);
        for (int j = 1; j <= J; ++j) {
            std::unordered_map<LMState, int, LMStateHash> smap;
            // S -> X (spanning [0, j], only if j <= max_span and X[0, j] non-empty)
            if (j <= max_span && !cell(0, j).empty()) {
                for (int xid : cell(0, j)) {
                    uint32_t rhs1[1] = {NT1_ID};
                    LMState nst; float lm_delta = 0.0f; int nt = 0;
                    combine_lm(rhs1, 1, true, xid, -1, true, nst, lm_delta, nt);
                    HEdge ed;
                    ed.c1 = xid; ed.is_glue = true; ed.rule_key = -1;
                    ed.edge_feats.f[0] = lm_delta;
                    ed.edge_score = ed.edge_feats.dot(weights);
                    add_edge_to_map(smap, nst, ed, nodes[xid].best_score + ed.edge_score);
                }
            }
            // S -> S[0..k] X[k..j]
            int k_lo = std::max(1, j - max_span);
            struct GItem { float est; int k; int rs; int rx; bool operator<(const GItem& o) const { return est < o.est; } };
            std::priority_queue<GItem> pq;
            std::set<std::tuple<int, int, int>> vis;
            for (int k = k_lo; k < j; ++k) {
                if (S_chart[k].empty() || cell(k, j).empty()) continue;
                float est = nodes[S_chart[k][0]].best_score + nodes[cell(k, j)[0]].best_score + weights[3];
                pq.push({est, k, 0, 0});
                vis.insert({k, 0, 0});
            }
            int popped = 0;
            while (!pq.empty() && popped < pop_limit) {
                GItem gi = pq.top(); pq.pop();
                ++popped;
                int sid_n = S_chart[gi.k][gi.rs];
                int xid_n = cell(gi.k, j)[gi.rx];
                uint32_t rhs2[2] = {NT1_ID, NT2_ID};
                LMState nst; float lm_delta = 0.0f; int nt = 0;
                // Note: sid_n already starts with BOS_ID inside its left boundary! Actually handle cleanly:
                // S[0..k] does NOT store BOS in left[0], so pass right_ctx directly to X!
                const LMState& sst = nodes[sid_n].st;
                const LMState& xst = nodes[xid_n].st;
                uint32_t ctx[8]; int clen = 0;
                for (int q = 0; q < sst.right_len; ++q) ctx[clen++] = sst.right[q];
                float ld = 0.0f;
                for (int q = 0; q < xst.left_len; ++q) {
                    uint32_t w = xst.left[q];
                    int u_ = std::min(clen, lm_ctx_max); float nlp = lm.score(w, ctx + (clen - u_), u_);
                    ld += (nlp - xst.left_old_lp[q]);
                    if (clen < 8) ctx[clen++] = w;
                    else { for (int z = 0; z < 7; ++z) ctx[z] = ctx[z + 1]; ctx[7] = w; }
                }
                nst = sst;
                if (!xst.is_short) {
                    nst.is_short = 0;
                    nst.right_len = xst.right_len;
                    for (int q = 0; q < xst.right_len; ++q) nst.right[q] = xst.right[q];
                } else {
                    // Combine sst.right + xst.left
                    uint32_t rc[8]; int rcl = 0;
                    for (int q = 0; q < sst.right_len; ++q) rc[rcl++] = sst.right[q];
                    for (int q = 0; q < xst.left_len; ++q) rc[rcl++] = xst.left[q];
                    int rl = std::min(rcl, lm_ctx_max);
                    if (rcl >= lm_ctx_max) nst.is_short = 0;
                    nst.right_len = static_cast<uint8_t>(rl);
                    for (int q = 0; q < rl; ++q) nst.right[q] = rc[rcl - rl + q];
                }
                nst.finalize();
                lm_delta = ld;
                (void)rhs2; (void)nt;

                HEdge ed;
                ed.c1 = sid_n; ed.c2 = xid_n; ed.is_glue = true; ed.rule_key = -1;
                ed.edge_feats.f[0] = lm_delta;
                ed.edge_feats.f[3] = 1.0f; // glue rule count
                ed.edge_score = ed.edge_feats.dot(weights);
                float tot = nodes[sid_n].best_score + nodes[xid_n].best_score + ed.edge_score;
                add_edge_to_map(smap, nst, ed, tot);

                auto push_g = [&](int nrs, int nrx) {
                    if (nrs >= static_cast<int>(S_chart[gi.k].size())) return;
                    if (nrx >= static_cast<int>(cell(gi.k, j).size())) return;
                    if (vis.insert({gi.k, nrs, nrx}).second) {
                        float est = nodes[S_chart[gi.k][nrs]].best_score + nodes[cell(gi.k, j)[nrx]].best_score + weights[3];
                        pq.push({est, gi.k, nrs, nrx});
                    }
                };
                push_g(gi.rs + 1, gi.rx);
                push_g(gi.rs, gi.rx + 1);
            }
            auto& sv = S_chart[j];
            sv.reserve(smap.size());
            for (const auto& kv : smap) sv.push_back(kv.second);
            std::sort(sv.begin(), sv.end(), [&](int a, int b) { return nodes[a].best_score > nodes[b].best_score; });
            if (static_cast<int>(sv.size()) > pop_limit) sv.resize(pop_limit);
        }

        // Wait: tiny fix on S -> X BOS state!
        // In S -> X above, we passed start_with_bos=true, so out_st.right might only have [BOS, w1] if X is short;
        // that's actually EXACT because when joining S[0..k] + X[k..j], ctx=[BOS, w1] correctly scores X[k..j]'s first word after BOS!
        // Add final EOS goal node!
        if (S_chart[J].empty()) {
            std::string out;
            for (int j = 0; j < J; ++j) { if (j) out.push_back(' '); out += src_toks[j]; }
            res_1best[sid] = out;
            if (!out_nbest.empty()) res_nbest[sid] = std::to_string(sid) + " ||| " + out + " ||| 0 0 0 0 0 0 0 0 0 0 0 0 0 0 ||| 0\n";
            continue;
        }
        int goal_id = static_cast<int>(nodes.size());
        HNode goal; goal.best_score = NEG_INF;
        for (int sid_n : S_chart[J]) {
            const LMState& sst = nodes[sid_n].st;
            float eos_lp = lm.score(EOS_ID, sst.right, sst.right_len);
            HEdge ed;
            ed.c1 = sid_n; ed.is_eos = true; ed.rule_key = -3;
            ed.edge_feats.f[0] = eos_lp;
            ed.edge_score = ed.edge_feats.dot(weights);
            int eid = static_cast<int>(edges.size());
            edges.push_back(ed);
            goal.in_edges.push_back(eid);
            float tot = nodes[sid_n].best_score + ed.edge_score;
            if (tot > goal.best_score) { goal.best_score = tot; goal.best_edge = eid; }
        }
        nodes.push_back(std::move(goal));

        // Helper to render derivation string and exact feature vector recursively!
        struct KEnt { float score; int edge_id; int r1; int r2; };
        std::vector<std::vector<KEnt>> kbest(nodes.size());
        std::vector<std::vector<int>> sorted_in(nodes.size());
        std::vector<uint8_t> init_d(nodes.size(), 0);
        struct QIt { float sc; int ei; int r1; int r2; bool operator<(const QIt& o) const { return sc < o.sc; } };
        std::vector<std::priority_queue<QIt>> pq_k(nodes.size());
        std::vector<std::set<std::tuple<int, int, int>>> vis_k(nodes.size());

        std::function<bool(int, int)> lazy_k = [&](int v, int k) -> bool {
            if (!init_d[v]) {
                init_d[v] = 1;
                auto& se = sorted_in[v];
                se = nodes[v].in_edges;
                std::sort(se.begin(), se.end(), [&](int a, int b) {
                    const HEdge& ea = edges[a]; const HEdge& eb = edges[b];
                    float sa = ea.edge_score + (ea.c1 >= 0 ? nodes[ea.c1].best_score : 0.0f) + (ea.c2 >= 0 ? nodes[ea.c2].best_score : 0.0f);
                    float sb = eb.edge_score + (eb.c1 >= 0 ? nodes[eb.c1].best_score : 0.0f) + (eb.c2 >= 0 ? nodes[eb.c2].best_score : 0.0f);
                    return sa > sb;
                });
                for (int ei = 0; ei < static_cast<int>(se.size()); ++ei) {
                    const HEdge& e = edges[se[ei]];
                    float sc = e.edge_score + (e.c1 >= 0 ? nodes[e.c1].best_score : 0.0f) + (e.c2 >= 0 ? nodes[e.c2].best_score : 0.0f);
                    pq_k[v].push({sc, ei, 0, 0});
                    vis_k[v].insert({ei, 0, 0});
                }
            }
            while (static_cast<int>(kbest[v].size()) <= k) {
                if (pq_k[v].empty()) return false;
                QIt top = pq_k[v].top(); pq_k[v].pop();
                int eid = sorted_in[v][top.ei];
                const HEdge& e = edges[eid];
                if (e.c1 >= 0 && !lazy_k(e.c1, top.r1)) continue;
                if (e.c2 >= 0 && !lazy_k(e.c2, top.r2)) continue;
                float exact_sc = e.edge_score + (e.c1 >= 0 ? kbest[e.c1][top.r1].score : 0.0f) + (e.c2 >= 0 ? kbest[e.c2][top.r2].score : 0.0f);
                kbest[v].push_back({exact_sc, eid, top.r1, top.r2});
                if (e.c1 >= 0 && top.r1 + 1 < nbest * 6 && vis_k[v].insert({top.ei, top.r1 + 1, top.r2}).second) {
                    if (lazy_k(e.c1, top.r1 + 1)) {
                        float sc = e.edge_score + kbest[e.c1][top.r1 + 1].score + (e.c2 >= 0 ? kbest[e.c2][top.r2].score : 0.0f);
                        pq_k[v].push({sc, top.ei, top.r1 + 1, top.r2});
                    }
                }
                if (e.c2 >= 0 && top.r2 + 1 < nbest * 6 && vis_k[v].insert({top.ei, top.r1, top.r2 + 1}).second) {
                    if (lazy_k(e.c2, top.r2 + 1)) {
                        float sc = e.edge_score + kbest[e.c1][top.r1].score + kbest[e.c2][top.r2 + 1].score;
                        pq_k[v].push({sc, top.ei, top.r1, top.r2 + 1});
                    }
                }
            }
            return true;
        };

        // Fix OOV rule cell reference cleanly by encoding e.rule_key = -10 - i (done on next line before render)
        // Quick scan? No, update right at creation — let's use simple patch via helper below? Better: fix directly in render!
        std::function<void(int, int, std::vector<std::string>&, HFeat&)> render2 =
            [&](int v, int r, std::vector<std::string>& out_w, HFeat& fv) {
            int eid = (nbest <= 1) ? nodes[v].best_edge : kbest[v][r].edge_id;
            int r1 = (nbest <= 1) ? 0 : kbest[v][r].r1;
            int r2 = (nbest <= 1) ? 0 : kbest[v][r].r2;
            const HEdge& e = edges[eid];
            fv.add(e.edge_feats);
            if (e.is_eos) {
                render2(e.c1, r1, out_w, fv);
            } else if (e.is_glue) {
                render2(e.c1, r1, out_w, fv);
                if (e.c2 >= 0) render2(e.c2, r2, out_w, fv);
            } else if (e.rule_key <= -10) {
                int cell_i = -(e.rule_key + 10);
                for (uint32_t oid : oov_cands[cell_i][e.rule_ent].out_ids) out_w.push_back(local_str[oid]);
            } else {
                const HRuleEntry& re = gr.entries[e.rule_ent];
                for (int k = 0; k < re.tgt_len; ++k) {
                    uint32_t tok = gr.tgt_pool[re.tgt_off + k];
                    if (tok == NT1_ID) render2(e.c1, r1, out_w, fv);
                    else if (tok == NT2_ID) render2(e.c2, r2, out_w, fv);
                    else out_w.push_back(gr.tgt_vocab.id2tok[tok]);
                }
            }
        };

        if (nbest <= 1) {
            std::vector<std::string> ow; HFeat fv;
            render2(goal_id, 0, ow, fv);
            std::string hyp;
            for (size_t k = 0; k < ow.size(); ++k) { if (k) hyp.push_back(' '); hyp += ow[k]; }
            if (hyp.empty()) hyp = src_toks[0];
            tot_tgt += ow.size();
            res_1best[sid] = std::move(hyp);
        } else {
            std::unordered_map<std::string, bool> dedup;
            std::string nbuf;
            int emitted = 0;
            for (int r = 0; r < nbest * 12 && emitted < nbest; ++r) {
                if (!lazy_k(goal_id, r)) break;
                std::vector<std::string> ow; HFeat fv;
                render2(goal_id, r, ow, fv);
                std::string hyp;
                for (size_t k = 0; k < ow.size(); ++k) { if (k) hyp.push_back(' '); hyp += ow[k]; }
                if (hyp.empty()) hyp = src_toks[0];
                if (dedup.count(hyp)) continue;
                dedup[hyp] = true;
                if (emitted == 0) { res_1best[sid] = hyp; tot_tgt += ow.size(); }
                nbuf += std::to_string(sid) + " ||| " + hyp + " ||| ";
                for (int f = 0; f < H_FEATS; ++f) {
                    if (f) nbuf.push_back(' ');
                    std::ostringstream oss; oss << std::setprecision(6) << fv.f[f];
                    nbuf += oss.str();
                }
                std::ostringstream oss; oss << " ||| " << std::setprecision(7) << kbest[goal_id][r].score << "\n";
                nbuf += oss.str();
                ++emitted;
            }
            if (emitted == 0) res_1best[sid] = src_toks[0];
            res_nbest[sid] = std::move(nbuf);
        }
    }

    if (!out_1best.empty()) {
        std::ofstream ofs(out_1best);
        for (const auto& l : res_1best) ofs << l << "\n";
    }
    if (!out_nbest.empty()) {
        std::ofstream ofs(out_nbest);
        for (const auto& b : res_nbest) ofs << b;
    }
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec).count();
    std::cerr << std::fixed << std::setprecision(2)
              << "Hiero decoded " << N << " sents in " << dt << "s (" << (N / std::max(0.01, dt)) << " sents/s). "
              << "OOV=" << tot_oov << "/" << tot_tok << " (" << (100.0 * tot_oov / std::max<uint64_t>(1, tot_tok)) << "%) "
              << "len_ratio=" << ((double)tot_tgt / std::max<uint64_t>(1, tot_tok)) << "\n";
    return 0;
}
