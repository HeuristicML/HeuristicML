#include <functional>
#include "lm_mkn.hpp"
#include <chrono>
#include <iomanip>
#include <queue>
#include <unordered_set>

using namespace smt;

static constexpr uint32_t NT1 = 0xFFFFFFFEu;
static constexpr uint32_t NT2 = 0xFFFFFFFDu;
static constexpr uint32_t NT_KEY = 0xFFFFFFFCu;  // trie edge for either NT1 or NT2
static constexpr int MAX_SRC_RHS = 5;
static constexpr int MAX_TGT_RHS = 7;
static constexpr int NUM_HFEATS = 13;
// Hiero features:
//  0: lm5 (word MKN 5-gram)
//  1: wp (target terminal word count)
//  2: rule_pen (non-glue rule count)
//  3: glue_pen (S -> S X count)
//  4: log p(f|e)
//  5: log lex(f|e)
//  6: log p(e|f)
//  7: log lex(e|f)
//  8: inverted (count of inverted 2-NT rules)
//  9: abstract (count of 1-NT/2-NT rules)
// 10: singleton (count <= 1.01 ? -1 : 0)
// 11: oov (-1 per OOV token)
// 12: cls_lm (optional online 7-gram Och class MKN LM)

template <int M>
struct LMEdge {
    uint32_t left[M] = {};
    uint32_t right[M] = {};
    uint8_t llen = 0;  // < M means full sequence fits inside left[0..llen-1] (and right == left)
    uint8_t rlen = 0;
    float prefix_lm = 0.0f;  // sum of log P(left[t] | left[0..t-1]) with empty left context

    bool operator==(const LMEdge& o) const {
        if (llen != o.llen || rlen != o.rlen) return false;
        for (uint8_t i = 0; i < llen; ++i) if (left[i] != o.left[i]) return false;
        for (uint8_t i = 0; i < rlen; ++i) if (right[i] != o.right[i]) return false;
        return true;
    }
    uint64_t hash() const {
        uint64_t h = 0x9e3779b97f4a7c15ULL ^ (static_cast<uint64_t>(llen) << 8) ^ rlen;
        for (uint8_t i = 0; i < llen; ++i) h = splitmix64(h * 1000003ULL + left[i] + 19ULL);
        for (uint8_t i = 0; i < rlen; ++i) h = splitmix64(h * 1000033ULL + right[i] + 37ULL);
        return h;
    }
};

// Exact LM combination helper: appends word sequence (or child LMEdge) onto running (cur_edge, cur_right_state)
template <int M>
inline float append_term_edge(const MKNLM& lm, uint32_t w, LMEdge<M>& edge, LMState& r_st) {
    LMState nst;
    float lp = lm.score_step(r_st, w, nst);
    r_st = nst;
    if (edge.llen < M) {
        // Compute prefix_lm contribution (from empty context over left[0..llen-1], w)
        LMState pst = lm.empty_state();
        for (uint8_t i = 0; i < edge.llen; ++i) { LMState tmp; lm.score_step(pst, edge.left[i], tmp); pst = tmp; }
        LMState tmp;
        edge.prefix_lm += lm.score_step(pst, w, tmp);
        edge.left[edge.llen++] = w;
    }
    if (edge.rlen < M) {
        edge.right[edge.rlen++] = w;
    } else {
        for (int i = 0; i < M - 1; ++i) edge.right[i] = edge.right[i + 1];
        edge.right[M - 1] = w;
    }
    return lp;
}

template <int M>
inline float append_child_edge(const MKNLM& lm, const LMEdge<M>& child, LMEdge<M>& edge, LMState& r_st) {
    // Re-score child.left[0..child.llen-1] starting from r_st, minus child.prefix_lm!
    float delta = -child.prefix_lm;
    bool was_empty = (edge.llen == 0);
    if (was_empty) {
        edge = child;
        // Initialize r_st from child.right
        r_st = lm.empty_state();
        for (uint8_t i = 0; i < child.rlen; ++i) {
            LMState tmp;
            lm.score_step(r_st, child.right[i], tmp);
            r_st = tmp;
        }
        return 0.0f;  // child's internal LM is already included in child.score!
    }
    for (uint8_t i = 0; i < child.llen; ++i) {
        LMState tmp;
        delta += lm.score_step(r_st, child.left[i], tmp);
        r_st = tmp;
    }
    // Update edge.left (if edge.llen < M)
    if (edge.llen < M) {
        for (uint8_t i = 0; i < child.llen && edge.llen < M; ++i) {
            LMState pst = lm.empty_state();
            for (uint8_t j = 0; j < edge.llen; ++j) { LMState t2; lm.score_step(pst, edge.left[j], t2); pst = t2; }
            LMState t2;
            edge.prefix_lm += lm.score_step(pst, child.left[i], t2);
            edge.left[edge.llen++] = child.left[i];
        }
    }
    // Update edge.right and r_st!
    if (child.rlen == M) {
        for (int i = 0; i < M; ++i) edge.right[i] = child.right[i];
        edge.rlen = M;
        r_st = lm.empty_state();
        for (int i = 0; i < M; ++i) { LMState t2; lm.score_step(r_st, edge.right[i], t2); r_st = t2; }
    } else {
        // child has < M total words (all in child.right == child.left), already pushed into r_st above!
        uint32_t comb[2 * M];
        int cn = 0;
        for (uint8_t i = 0; i < edge.rlen; ++i) comb[cn++] = edge.right[i];
        for (uint8_t i = 0; i < child.rlen; ++i) comb[cn++] = child.right[i];
        int st = (cn > M) ? (cn - M) : 0;
        edge.rlen = static_cast<uint8_t>(cn - st);
        for (int i = 0; i < edge.rlen; ++i) edge.right[i] = comb[st + i];
    }
    return delta;
}

template <int M>
inline float finalize_bos_eos(const MKNLM& lm, const LMEdge<M>& root) {
    float delta = -root.prefix_lm;
    LMState st = lm.bos_state();
    for (uint8_t i = 0; i < root.llen; ++i) {
        LMState tmp;
        delta += lm.score_step(st, root.left[i], tmp);
        st = tmp;
    }
    if (root.llen >= M) {
        // EOS only depends on last M words (root.right)
        st = lm.empty_state();
        for (uint8_t i = 0; i < root.rlen; ++i) { LMState tmp; lm.score_step(st, root.right[i], tmp); st = tmp; }
    }
    LMState tmp;
    delta += lm.score_step(st, Vocab::EOS, tmp);
    return delta;
}

struct Rule {
    uint8_t arity = 0;
    uint8_t inverted = 0;
    uint8_t tlen = 0;
    uint8_t n_terms = 0;
    bool is_oov = false;
    bool is_glue = false;
    bool is_sing = false;
    uint32_t t[MAX_TGT_RHS] = {};       // pt tgt vocab IDs (or NT1/NT2)
    uint32_t lm_t[MAX_TGT_RHS] = {};    // word LM vocab IDs (or NT1/NT2)
    uint32_t clm_t[MAX_TGT_RHS] = {};   // class LM vocab IDs (or NT1/NT2)
    std::string oov_str;
    float feat[4] = {};                 // pfe, lfe, pef, lef
    float pre_score = 0.0f;             // weighted rule features + internal terminal LM (for cube sorting!)
};

struct TrieNode {
    std::unordered_map<uint32_t, int> children;
    std::vector<Rule> rules;  // sorted descending by pre_score
};

struct Hyp {
    LMEdge<4> lm_e;
    LMEdge<6> clm_e;
    float score = -1e30f;
    // Backpointer arcs for k-best extraction
    struct EdgeBP {
        const Rule* rule = nullptr;  // nullptr for glue S->X or S->SX (handled by kind)
        uint8_t kind = 0;            // 0=normal rule, 1=glue_start(S->X), 2=glue_cont(S->SX)
        int c1 = -1, c2 = -1;        // global item indices (-1 if unused)
        float delta_score = 0.0f;
        float delta_feat[NUM_HFEATS];
    };
    int best_bp = 0;
    std::vector<EdgeBP> bps;
};

struct StateKey {
    LMEdge<4> lm_e;
    uint32_t clm_h;
    bool operator==(const StateKey& o) const { return clm_h == o.clm_h && lm_e == o.lm_e; }
};
struct StateHash {
    size_t operator()(const StateKey& k) const {
        return static_cast<size_t>(splitmix64(k.lm_e.hash() ^ (static_cast<uint64_t>(k.clm_h) * 2654435761ULL)));
    }
};

void parse_hweights(const std::string& s, std::vector<float>& w) {
    w.assign(NUM_HFEATS, 0.0f);
    std::stringstream ss(s);
    std::string tok;
    int i = 0;
    while (std::getline(ss, tok, ',') && i < NUM_HFEATS) w[i++] = std::strtof(tok.c_str(), nullptr);
}

int main(int argc, char** argv) {
    std::string gram_path, lm_path, clm_path, cmap_path, in_path, out_path, nbest_out, weights_file, weights_str;
    int max_span = 10;
    int cube_pop = 150;
    int cell_limit = 60;
    int max_rules_per_node = 15;
    int nbest = 1;
    int num_threads = get_num_threads(4);

    // Sane default weights
    std::vector<float> W = {
        0.50f,  // 0: lm5
        1.50f,  // 1: wp
       -0.10f,  // 2: rule_pen
       -0.25f,  // 3: glue_pen
        0.35f,  // 4: log p(f|e)
        0.20f,  // 5: log lex(f|e)
        0.35f,  // 6: log p(e|f)
        0.20f,  // 7: log lex(e|f)
        0.00f,  // 8: inverted
        0.00f,  // 9: abstract
        1.20f,  // 10: singleton (-1 if count<=1)
        3.00f,  // 11: oov (-1 per OOV)
        0.35f   // 12: cls_lm7
    };

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() { return argv[++i]; };
        if (a == "--gram") gram_path = next();
        else if (a == "--lm") lm_path = next();
        else if (a == "--cls_lm") clm_path = next();
        else if (a == "--cls_map") cmap_path = next();
        else if (a == "--in") in_path = next();
        else if (a == "--out") out_path = next();
        else if (a == "--nbest_out") nbest_out = next();
        else if (a == "--nbest") nbest = std::atoi(next());
        else if (a == "--weights") { weights_str = next(); parse_hweights(weights_str, W); }
        else if (a == "--weights_file") {
            weights_file = next();
            std::ifstream f(weights_file);
            std::string l; std::getline(f, l);
            parse_hweights(l, W);
        }
        else if (a == "--max_span") max_span = std::atoi(next());
        else if (a == "--cube_pop") cube_pop = std::atoi(next());
        else if (a == "--cell_limit") cell_limit = std::atoi(next());
        else if (a == "--max_rules") max_rules_per_node = std::atoi(next());
        else if (a == "--threads") num_threads = std::atoi(next());
        else { std::cerr << "Unknown arg: " << a << "\n"; return 1; }
    }
    if (gram_path.empty() || lm_path.empty() || in_path.empty() || out_path.empty()) {
        std::cerr << "Usage: hiero_decode --gram G --lm LM --in IN --out OUT [opts]\n";
        return 1;
    }

    auto t0 = std::chrono::steady_clock::now();
    MKNLM lm;
    lm.load(lm_path);

    bool use_clm = (!clm_path.empty() && !cmap_path.empty() && std::abs(W[12]) > 1e-6f);
    MKNLM clm;
    std::unordered_map<std::string, std::string> word2cstr;
    uint32_t clm_c0 = 0;
    if (use_clm) {
        clm.load(clm_path);
        std::ifstream fc(cmap_path);
        std::string w; int c;
        while (fc >> w >> c) word2cstr[w] = "C" + std::to_string(c);
        clm_c0 = clm.word_id("C0");
    }

    Vocab g_src_v, g_tgt_v;
    g_src_v.load(gram_path + ".src_v");
    g_tgt_v.load(gram_path + ".tgt_v");

    std::vector<uint32_t> tgt2lm(g_tgt_v.size(), Vocab::UNK);
    std::vector<uint32_t> tgt2clm(g_tgt_v.size(), clm_c0);
    for (uint32_t i = 0; i < g_tgt_v.size(); ++i) {
        tgt2lm[i] = lm.word_id(g_tgt_v.id2str[i]);
        if (use_clm) {
            auto it = word2cstr.find(g_tgt_v.id2str[i]);
            tgt2clm[i] = (it == word2cstr.end()) ? clm_c0 : clm.word_id(it->second);
        }
    }

    // Load inputs and collect all active token unigrams + ordered bigrams (fast conservative filter for Hiero!)
    std::vector<std::vector<std::string>> raw_inputs;
    std::vector<std::vector<uint32_t>> src_ids;
    std::unordered_set<uint32_t> active_toks;
    std::unordered_set<uint64_t> active_pairs;  // (w1, w2) with distance <= max_span - 1
    active_toks.reserve(1 << 16);
    active_pairs.reserve(1 << 20);
    {
        std::ifstream fin(in_path);
        std::string line;
        std::vector<std::string> toks;
        while (std::getline(fin, line)) {
            split_ws(line, toks);
            raw_inputs.push_back(toks);
            std::vector<uint32_t> ids;
            ids.reserve(toks.size());
            for (const auto& w : toks) {
                uint32_t id = g_src_v.get(w);
                ids.push_back(id);
                if (id != Vocab::UNK) active_toks.insert(id);
            }
            int S = static_cast<int>(ids.size());
            for (int i = 0; i < S; ++i) {
                if (ids[i] == Vocab::UNK) continue;
                int lim = std::min(S - 1, i + max_span - 1);
                for (int j = i + 1; j <= lim; ++j) {
                    if (ids[j] != Vocab::UNK) {
                        active_pairs.insert((static_cast<uint64_t>(ids[i]) << 32) | ids[j]);
                    }
                }
            }
            src_ids.push_back(std::move(ids));
        }
    }

    // Stream binary grammar once into TrieNode pool (filtering strictly to active patterns!)
    std::vector<TrieNode> trie(1);  // root = 0
    uint64_t kept_src = 0, kept_rules = 0, kept_abs = 0, kept_inv = 0;
    {
        struct BufReader {
            FILE* f = nullptr;
            std::vector<uint8_t> buf;
            size_t pos = 0, len = 0;
            explicit BufReader(const std::string& p) : f(std::fopen(p.c_str(), "rb")), buf(1 << 22) {
                if (!f) { std::cerr << "Cannot open gram: " << p << "\n"; std::exit(1); }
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
            inline void read(void* dst, size_t n) { ensure(n); std::memcpy(dst, buf.data() + pos, n); pos += n; }
            inline void skip(size_t n) {
                if (pos + n <= len) { pos += n; return; }
                size_t rem = len - pos; pos = len = 0;
                if (n - rem >= buf.size()) std::fseek(f, static_cast<long>(n - rem), SEEK_CUR);
                else { ensure(n - rem); pos += (n - rem); }
            }
        } in(gram_path);

        uint32_t magic = 0; uint64_t tot_s = 0, tot_r = 0;
        in.read(&magic, sizeof(magic));
        in.read(&tot_s, sizeof(tot_s));
        in.read(&tot_r, sizeof(tot_r));
        if (magic != 0x48494531u) { std::cerr << "Bad gram magic\n"; return 1; }

        uint32_t sbuf[8], tbuf[8];
        float feat_buf[4];
        for (uint64_t s = 0; s < tot_s; ++s) {
            uint8_t sl = 0; uint16_t no = 0;
            in.read(&sl, 1);
            in.read(sbuf, sl * sizeof(uint32_t));
            in.read(&no, sizeof(no));

            // Fast conservative filter: all terminals must be active AND every ordered terminal pair must be active!
            bool ok = true;
            uint32_t terms[8]; int nt_c = 0;
            for (int i = 0; i < sl; ++i) {
                if (sbuf[i] == NT1 || sbuf[i] == NT2) continue;
                if (active_toks.find(sbuf[i]) == active_toks.end()) { ok = false; break; }
                terms[nt_c++] = sbuf[i];
            }
            if (ok && nt_c >= 2) {
                for (int i = 0; i < nt_c && ok; ++i) {
                    for (int j = i + 1; j < nt_c; ++j) {
                        uint64_t pk = (static_cast<uint64_t>(terms[i]) << 32) | terms[j];
                        if (active_pairs.find(pk) == active_pairs.end()) { ok = false; break; }
                    }
                }
            }
            if (!ok) {
                for (uint16_t j = 0; j < no; ++j) {
                    uint8_t tl = 0;
                    in.read(&tl, 1);
                    in.skip(3 + tl * sizeof(uint32_t) + sizeof(float) + sizeof(feat_buf));
                }
                continue;
            }

            // Insert into trie (map NT1/NT2 -> NT_KEY)
            int cur = 0;
            for (int i = 0; i < sl; ++i) {
                uint32_t key = (sbuf[i] == NT1 || sbuf[i] == NT2) ? NT_KEY : sbuf[i];
                auto it = trie[cur].children.find(key);
                if (it == trie[cur].children.end()) {
                    int nid = static_cast<int>(trie.size());
                    trie[cur].children.emplace(key, nid);
                    trie.emplace_back();
                    cur = nid;
                } else {
                    cur = it->second;
                }
            }
            auto& vec = trie[cur].rules;
            vec.reserve(no);
            for (uint16_t j = 0; j < no; ++j) {
                uint8_t hdr[4];
                float cnt = 0.0f;
                in.read(hdr, 4);
                uint8_t tl = hdr[0], arity = hdr[1], inv = hdr[2];
                in.read(tbuf, tl * sizeof(uint32_t));
                in.read(&cnt, sizeof(cnt));
                in.read(feat_buf, sizeof(feat_buf));
                Rule r;
                r.tlen = tl; r.arity = arity; r.inverted = inv;
                r.is_sing = (cnt <= 1.01f);
                std::memcpy(r.feat, feat_buf, sizeof(feat_buf));
                int n_term = 0;
                float ilm = 0.0f, iclm = 0.0f;
                LMState st_l = lm.empty_state(), st_c = use_clm ? clm.empty_state() : LMState{};
                for (int i = 0; i < tl; ++i) {
                    r.t[i] = tbuf[i];
                    if (tbuf[i] == NT1 || tbuf[i] == NT2) {
                        r.lm_t[i] = tbuf[i]; r.clm_t[i] = tbuf[i];
                        st_l = lm.empty_state();
                        if (use_clm) st_c = clm.empty_state();
                    } else {
                        r.lm_t[i] = tgt2lm[tbuf[i]];
                        r.clm_t[i] = use_clm ? tgt2clm[tbuf[i]] : 0;
                        LMState tmp;
                        ilm += lm.score_step(st_l, r.lm_t[i], tmp); st_l = tmp;
                        if (use_clm) { iclm += clm.score_step(st_c, r.clm_t[i], tmp); st_c = tmp; }
                        ++n_term;
                    }
                }
                r.n_terms = static_cast<uint8_t>(n_term);
                r.pre_score = W[0] * ilm + W[1] * n_term + W[2] * 1.0f
                            + W[4] * r.feat[0] + W[5] * r.feat[1] + W[6] * r.feat[2] + W[7] * r.feat[3]
                            + W[8] * inv + W[9] * (arity > 0 ? 1.0f : 0.0f)
                            + W[10] * (r.is_sing ? -1.0f : 0.0f)
                            + W[12] * iclm;
                vec.push_back(std::move(r));
            }
            if (static_cast<int>(vec.size()) > max_rules_per_node) {
                std::partial_sort(vec.begin(), vec.begin() + max_rules_per_node, vec.end(),
                                  [](const Rule& a, const Rule& b) { return a.pre_score > b.pre_score; });
                vec.resize(max_rules_per_node);
            } else {
                std::sort(vec.begin(), vec.end(),
                          [](const Rule& a, const Rule& b) { return a.pre_score > b.pre_score; });
            }
            kept_src++;
            kept_rules += vec.size();
            for (const auto& rr : vec) { if (rr.arity > 0) kept_abs++; if (rr.inverted) kept_inv++; }
        }
    }
    auto t_load = std::chrono::steady_clock::now();
    std::cerr << "[hiero_dec] Active src=" << kept_src << " rules=" << kept_rules
              << " abs=" << kept_abs << " inv=" << kept_inv
              << " use_clm=" << use_clm
              << " load=" << std::chrono::duration<double>(t_load - t0).count() << "s\n";

    std::vector<std::string> out_lines(raw_inputs.size());
    std::vector<std::vector<std::pair<std::string, std::array<float, NUM_HFEATS>>>> nbest_res;
    std::vector<std::vector<float>> nbest_scores;
    if (!nbest_out.empty() && nbest > 0) {
        nbest_res.resize(raw_inputs.size());
        nbest_scores.resize(raw_inputs.size());
    }

    auto decode_sent = [&](const std::vector<std::string>& raw_toks,
                           const std::vector<uint32_t>& sids,
                           int want_nbest,
                           std::vector<std::pair<std::string, std::array<float, NUM_HFEATS>>>* out_nb,
                           std::vector<float>* out_sc) -> std::string {
        int S = static_cast<int>(sids.size());
        if (S == 0) return "";
        if (S > 180) {
            std::string fb;
            for (size_t i = 0; i < raw_toks.size(); ++i) { if (i) fb.push_back(' '); fb += raw_toks[i]; }
            if (out_nb && out_sc) {
                std::array<float, NUM_HFEATS> z{}; z[1] = static_cast<float>(S); z[11] = -static_cast<float>(S);
                out_nb->push_back({fb, z}); out_sc->push_back(0.0f);
            }
            return fb;
        }

        // Global pool of Hyp items; cell_X[i*S+j] and cell_S[j] store sorted descending Hyp indices!
        std::vector<Hyp> pool;
        pool.reserve(S * max_span * cell_limit + 512);
        std::vector<std::vector<int>> cell_X(static_cast<size_t>(S) * S);
        std::vector<std::vector<int>> cell_S(S);
        std::vector<Rule> oov_rules(S);

        // Apply a rule / glue transition and return exact (score, edge, clm_edge, feats)
        auto eval_rule = [&](const Rule& r, int c1_idx, int c2_idx,
                             LMEdge<4>& out_le, LMEdge<6>& out_ce,
                             float out_f[NUM_HFEATS], float& out_delta) {
            std::memset(out_f, 0, sizeof(float) * NUM_HFEATS);
            out_le = LMEdge<4>{}; out_ce = LMEdge<6>{};
            LMState rs_l = lm.empty_state(), rs_c = use_clm ? clm.empty_state() : LMState{};
            float d_lm = 0.0f, d_clm = 0.0f;
            for (int k = 0; k < r.tlen; ++k) {
                uint32_t tok = r.lm_t[k];
                if (tok == NT1) {
                    const auto& ch = pool[c1_idx];
                    d_lm += append_child_edge<4>(lm, ch.lm_e, out_le, rs_l);
                    if (use_clm) d_clm += append_child_edge<6>(clm, ch.clm_e, out_ce, rs_c);
                } else if (tok == NT2) {
                    const auto& ch = pool[c2_idx];
                    d_lm += append_child_edge<4>(lm, ch.lm_e, out_le, rs_l);
                    if (use_clm) d_clm += append_child_edge<6>(clm, ch.clm_e, out_ce, rs_c);
                } else {
                    d_lm += append_term_edge<4>(lm, tok, out_le, rs_l);
                    if (use_clm) d_clm += append_term_edge<6>(clm, r.clm_t[k], out_ce, rs_c);
                }
            }
            out_f[0] = d_lm;
            out_f[1] = static_cast<float>(r.n_terms);
            out_f[2] = r.is_oov ? 0.0f : 1.0f;
            out_f[3] = 0.0f;
            out_f[4] = r.feat[0]; out_f[5] = r.feat[1]; out_f[6] = r.feat[2]; out_f[7] = r.feat[3];
            out_f[8] = static_cast<float>(r.inverted);
            out_f[9] = (r.arity > 0) ? 1.0f : 0.0f;
            out_f[10] = r.is_sing ? -1.0f : 0.0f;
            out_f[11] = r.is_oov ? -1.0f : 0.0f;
            out_f[12] = d_clm;
            out_delta = 0.0f;
            for (int f = 0; f < NUM_HFEATS; ++f) out_delta += W[f] * out_f[f];
        };

        // Helper: insert/recombine into cell_map & temp list
        auto add_to_cell = [&](std::unordered_map<StateKey, int, StateHash>& cmap,
                               std::vector<int>& out_ids,
                               const LMEdge<4>& le, const LMEdge<6>& ce,
                               float total_sc, const Hyp::EdgeBP& bp) {
            uint32_t ch = use_clm ? static_cast<uint32_t>(ce.hash()) : 0u;
            StateKey sk{le, ch};
            auto it = cmap.find(sk);
            if (it == cmap.end()) {
                int nid = static_cast<int>(pool.size());
                Hyp h;
                h.lm_e = le; h.clm_e = ce; h.score = total_sc; h.best_bp = 0;
                if (want_nbest > 1) h.bps.push_back(bp);
                else { h.bps.resize(1); h.bps[0] = bp; }
                pool.push_back(std::move(h));
                cmap.emplace(sk, nid);
                out_ids.push_back(nid);
            } else {
                auto& ex = pool[it->second];
                if (want_nbest > 1) {
                    int bi = static_cast<int>(ex.bps.size());
                    ex.bps.push_back(bp);
                    if (total_sc > ex.score) { ex.score = total_sc; ex.best_bp = bi; ex.clm_e = ce; }
                } else if (total_sc > ex.score) {
                    ex.score = total_sc; ex.bps[0] = bp; ex.best_bp = 0; ex.clm_e = ce;
                }
            }
        };

        // 1. CKY+ bottom-up over X[i, j] for span len = 1 .. max_span
        struct Match {
            const std::vector<Rule>* rules;
            int n1_s, n1_e, n2_s, n2_e;
        };
        std::vector<Match> matches;
        std::function<void(int, int, int, int, int, int, int, int, int)> dfs_match;

        for (int len = 1; len <= max_span && len <= S; ++len) {
            for (int i = 0; i + len <= S; ++i) {
                int j = i + len - 1;
                matches.clear();
                // Match trie patterns covering exactly [i, j]
                dfs_match = [&](int node, int pos, int nt_cnt, int n1s, int n1e, int n2s, int n2e, bool has_term, int rhs_len) {
                    if (pos == j + 1) {
                        if (has_term && !trie[node].rules.empty()) {
                            matches.push_back({&trie[node].rules, n1s, n1e, n2s, n2e});
                        }
                        return;
                    }
                    if (rhs_len >= MAX_SRC_RHS) return;
                    // Terminal transition
                    if (sids[pos] != Vocab::UNK) {
                        auto it = trie[node].children.find(sids[pos]);
                        if (it != trie[node].children.end()) {
                            dfs_match(it->second, pos + 1, nt_cnt, n1s, n1e, n2s, n2e, true, rhs_len + 1);
                        }
                    }
                    // NT wildcard transition (max 2 NTs, never covering entire [i, j], no adjacent NTs? handled by trie!)
                    if (nt_cnt < 2) {
                        auto it = trie[node].children.find(NT_KEY);
                        if (it != trie[node].children.end()) {
                            int q_lim = std::min(j, pos + max_span - 1);
                            for (int q = pos; q <= q_lim; ++q) {
                                if (pos == i && q == j) continue;
                                if (cell_X[pos * S + q].empty()) continue;
                                if (nt_cnt == 0) dfs_match(it->second, q + 1, 1, pos, q, -1, -1, has_term, rhs_len + 1);
                                else dfs_match(it->second, q + 1, 2, n1s, n1e, pos, q, has_term, rhs_len + 1);
                            }
                        }
                    }
                };
                dfs_match(0, i, 0, -1, -1, -1, -1, false, 0);

                // Cube Pruning over all matched cubes!
                struct CubeItem {
                    float est;
                    int mi, ri, i1, i2;
                    bool operator<(const CubeItem& o) const { return est < o.est; }
                };
                std::priority_queue<CubeItem> pq;
                std::unordered_set<uint64_t> vis;
                vis.reserve(cube_pop * 4 + 16);
                auto push_cube = [&](int mi, int ri, int i1, int i2) {
                    const auto& m = matches[mi];
                    if (ri >= static_cast<int>(m.rules->size())) return;
                    const auto& r = (*m.rules)[ri];
                    float s1 = 0.0f, s2 = 0.0f;
                    if (r.arity >= 1) {
                        const auto& c1 = cell_X[m.n1_s * S + m.n1_e];
                        if (i1 >= static_cast<int>(c1.size())) return;
                        s1 = pool[c1[i1]].score;
                    } else if (i1 > 0) return;
                    if (r.arity == 2) {
                        const auto& c2 = cell_X[m.n2_s * S + m.n2_e];
                        if (i2 >= static_cast<int>(c2.size())) return;
                        s2 = pool[c2[i2]].score;
                    } else if (i2 > 0) return;
                    uint64_t vk = (static_cast<uint64_t>(mi) << 32) | (static_cast<uint64_t>(ri) << 16)
                                | (static_cast<uint64_t>(i1) << 8) | static_cast<uint64_t>(i2);
                    if (!vis.insert(vk).second) return;
                    pq.push({r.pre_score + s1 + s2, mi, ri, i1, i2});
                };

                for (int mi = 0; mi < static_cast<int>(matches.size()); ++mi) {
                    push_cube(mi, 0, 0, 0);
                }

                std::unordered_map<StateKey, int, StateHash> cmap;
                cmap.reserve(cell_limit * 2 + 16);
                auto& out_vec = cell_X[i * S + j];
                int pops = 0;
                while (!pq.empty() && pops < cube_pop) {
                    CubeItem top = pq.top(); pq.pop();
                    ++pops;
                    const auto& m = matches[top.mi];
                    const auto& r = (*m.rules)[top.ri];
                    int c1_idx = (r.arity >= 1) ? cell_X[m.n1_s * S + m.n1_e][top.i1] : -1;
                    int c2_idx = (r.arity == 2) ? cell_X[m.n2_s * S + m.n2_e][top.i2] : -1;
                    LMEdge<4> le; LMEdge<6> ce;
                    Hyp::EdgeBP bp;
                    bp.rule = &r; bp.kind = 0; bp.c1 = c1_idx; bp.c2 = c2_idx;
                    eval_rule(r, c1_idx, c2_idx, le, ce, bp.delta_feat, bp.delta_score);
                    float tot = bp.delta_score + (c1_idx >= 0 ? pool[c1_idx].score : 0.0f)
                                               + (c2_idx >= 0 ? pool[c2_idx].score : 0.0f);
                    add_to_cell(cmap, out_vec, le, ce, tot, bp);

                    push_cube(top.mi, top.ri + 1, top.i1, top.i2);
                    if (r.arity >= 1) push_cube(top.mi, top.ri, top.i1 + 1, top.i2);
                    if (r.arity == 2) push_cube(top.mi, top.ri, top.i1, top.i2 + 1);
                }

                // OOV fallback for single words without ANY matching rule
                if (len == 1 && out_vec.empty()) {
                    Rule& ov = oov_rules[i];
                    ov.arity = 0; ov.inverted = 0; ov.tlen = 1; ov.n_terms = 1;
                    ov.is_oov = true; ov.oov_str = raw_toks[i];
                    ov.lm_t[0] = lm.word_id(raw_toks[i]);
                    if (use_clm) {
                        auto it = word2cstr.find(raw_toks[i]);
                        ov.clm_t[0] = (it == word2cstr.end()) ? clm_c0 : clm.word_id(it->second);
                    }
                    LMEdge<4> le; LMEdge<6> ce;
                    Hyp::EdgeBP bp; bp.rule = &ov; bp.kind = 0; bp.c1 = -1; bp.c2 = -1;
                    eval_rule(ov, -1, -1, le, ce, bp.delta_feat, bp.delta_score);
                    add_to_cell(cmap, out_vec, le, ce, bp.delta_score, bp);
                }

                if (static_cast<int>(out_vec.size()) > cell_limit) {
                    std::partial_sort(out_vec.begin(), out_vec.begin() + cell_limit, out_vec.end(),
                                      [&](int a, int b) { return pool[a].score > pool[b].score; });
                    out_vec.resize(cell_limit);
                } else {
                    std::sort(out_vec.begin(), out_vec.end(),
                              [&](int a, int b) { return pool[a].score > pool[b].score; });
                }
            }
        }

        // 2. Glue Grammar S[0, j] (S -> X, S -> S X)
        for (int j = 0; j < S; ++j) {
            std::unordered_map<StateKey, int, StateHash> cmap;
            cmap.reserve(cell_limit * 2 + 16);
            auto& sv = cell_S[j];

            // S -> X[0, j]
            if (j < max_span) {
                for (int xi : cell_X[0 * S + j]) {
                    Hyp::EdgeBP bp;
                    bp.kind = 1; bp.c1 = xi; bp.c2 = -1; bp.rule = nullptr;
                    std::memset(bp.delta_feat, 0, sizeof(bp.delta_feat));
                    bp.delta_score = 0.0f;
                    add_to_cell(cmap, sv, pool[xi].lm_e, pool[xi].clm_e, pool[xi].score, bp);
                }
            }
            // S -> S[0, k] X[k+1, j] via Cube Pruning!
            struct GCube { float est; int k, si, xi; bool operator<(const GCube& o) const { return est < o.est; } };
            std::priority_queue<GCube> pq;
            std::unordered_set<uint64_t> vis;
            int k_min = std::max(0, j - max_span);
            auto push_g = [&](int k, int si, int xi) {
                if (si >= static_cast<int>(cell_S[k].size())) return;
                if (xi >= static_cast<int>(cell_X[(k + 1) * S + j].size())) return;
                uint64_t vk = (static_cast<uint64_t>(k) << 24) | (static_cast<uint64_t>(si) << 12) | static_cast<uint64_t>(xi);
                if (!vis.insert(vk).second) return;
                float est = pool[cell_S[k][si]].score + pool[cell_X[(k + 1) * S + j][xi]].score + W[3];
                pq.push({est, k, si, xi});
            };
            for (int k = k_min; k < j; ++k) {
                if (!cell_S[k].empty() && !cell_X[(k + 1) * S + j].empty()) push_g(k, 0, 0);
            }
            int pops = 0;
            while (!pq.empty() && pops < cube_pop + 60) {
                GCube top = pq.top(); pq.pop();
                ++pops;
                int s_idx = cell_S[top.k][top.si];
                int x_idx = cell_X[(top.k + 1) * S + j][top.xi];
                LMEdge<4> le = pool[s_idx].lm_e;
                LMEdge<6> ce = pool[s_idx].clm_e;
                LMState rs_l = lm.empty_state(), rs_c = use_clm ? clm.empty_state() : LMState{};
                for (uint8_t u = 0; u < le.rlen; ++u) { LMState t; lm.score_step(rs_l, le.right[u], t); rs_l = t; }
                if (use_clm) for (uint8_t u = 0; u < ce.rlen; ++u) { LMState t; clm.score_step(rs_c, ce.right[u], t); rs_c = t; }
                float d_lm = append_child_edge<4>(lm, pool[x_idx].lm_e, le, rs_l);
                float d_clm = use_clm ? append_child_edge<6>(clm, pool[x_idx].clm_e, ce, rs_c) : 0.0f;

                Hyp::EdgeBP bp;
                bp.kind = 2; bp.c1 = s_idx; bp.c2 = x_idx; bp.rule = nullptr;
                std::memset(bp.delta_feat, 0, sizeof(bp.delta_feat));
                bp.delta_feat[0] = d_lm;
                bp.delta_feat[3] = 1.0f;
                bp.delta_feat[12] = d_clm;
                bp.delta_score = W[0] * d_lm + W[3] * 1.0f + W[12] * d_clm;
                float tot = pool[s_idx].score + pool[x_idx].score + bp.delta_score;
                add_to_cell(cmap, sv, le, ce, tot, bp);

                push_g(top.k, top.si + 1, top.xi);
                push_g(top.k, top.si, top.xi + 1);
            }
            if (static_cast<int>(sv.size()) > cell_limit) {
                std::partial_sort(sv.begin(), sv.begin() + cell_limit, sv.end(),
                                  [&](int a, int b) { return pool[a].score > pool[b].score; });
                sv.resize(cell_limit);
            } else {
                std::sort(sv.begin(), sv.end(),
                          [&](int a, int b) { return pool[a].score > pool[b].score; });
            }
        }

        // 3. Super-root Goal node closing BOS & EOS!
        if (cell_S[S - 1].empty()) {
            std::string fb;
            for (size_t i = 0; i < raw_toks.size(); ++i) { if (i) fb.push_back(' '); fb += raw_toks[i]; }
            if (out_nb && out_sc) {
                std::array<float, NUM_HFEATS> z{}; z[1] = static_cast<float>(S); z[11] = -static_cast<float>(S);
                out_nb->push_back({fb, z}); out_sc->push_back(0.0f);
            }
            return fb;
        }
        int goal_id = static_cast<int>(pool.size());
        Hyp goal;
        goal.score = -1e30f;
        for (int si : cell_S[S - 1]) {
            float d_lm = finalize_bos_eos<4>(lm, pool[si].lm_e);
            float d_clm = use_clm ? finalize_bos_eos<6>(clm, pool[si].clm_e) : 0.0f;
            Hyp::EdgeBP bp;
            bp.kind = 3; bp.c1 = si; bp.c2 = -1; bp.rule = nullptr;
            std::memset(bp.delta_feat, 0, sizeof(bp.delta_feat));
            bp.delta_feat[0] = d_lm; bp.delta_feat[12] = d_clm;
            bp.delta_score = W[0] * d_lm + W[12] * d_clm;
            float tot = pool[si].score + bp.delta_score;
            int bi = static_cast<int>(goal.bps.size());
            goal.bps.push_back(bp);
            if (tot > goal.score) { goal.score = tot; goal.best_bp = bi; }
        }
        pool.push_back(std::move(goal));

        // Fast 1-best reconstruction
        std::function<void(int, int, std::vector<std::string>&)> emit_1best;
        emit_1best = [&](int nid, int bpi, std::vector<std::string>& out_w) {
            const auto& bp = pool[nid].bps[bpi];
            if (bp.kind == 1 || bp.kind == 3) { emit_1best(bp.c1, pool[bp.c1].best_bp, out_w); return; }
            if (bp.kind == 2) { emit_1best(bp.c1, pool[bp.c1].best_bp, out_w); emit_1best(bp.c2, pool[bp.c2].best_bp, out_w); return; }
            const Rule& r = *bp.rule;
            if (r.is_oov) { out_w.push_back(r.oov_str); return; }
            for (int k = 0; k < r.tlen; ++k) {
                if (r.t[k] == NT1) emit_1best(bp.c1, pool[bp.c1].best_bp, out_w);
                else if (r.t[k] == NT2) emit_1best(bp.c2, pool[bp.c2].best_bp, out_w);
                else out_w.push_back(g_tgt_v.id2str[r.t[k]]);
            }
        };

        if (want_nbest <= 1) {
            std::vector<std::string> w;
            emit_1best(goal_id, pool[goal_id].best_bp, w);
            std::string s;
            for (size_t i = 0; i < w.size(); ++i) { if (i) s.push_back(' '); s += w[i]; }
            return s;
        }

        // Exact Huang & Chiang (2005) Algorithm 3 lazy k-best on the CKY+ hypergraph!
        // Sort each visited node's incoming bps descending by (bp.delta_score + child scores)
        struct Deriv {
            float score;
            int bp_idx;
            int r1, r2;  // ranks into children's k-best lists
            std::string str;
            std::array<float, NUM_HFEATS> feats;
        };
        std::unordered_map<int, std::vector<Deriv>> kbest_cache;
        std::unordered_map<int, std::vector<int>> bp_order;

        auto get_bp_order = [&](int nid) -> const std::vector<int>& {
            auto it = bp_order.find(nid);
            if (it != bp_order.end()) return it->second;
            const auto& bps = pool[nid].bps;
            std::vector<int> ord(bps.size());
            for (size_t i = 0; i < bps.size(); ++i) ord[i] = static_cast<int>(i);
            std::sort(ord.begin(), ord.end(), [&](int a, int b) {
                auto sc = [&](int idx) {
                    const auto& bp = bps[idx];
                    return bp.delta_score + (bp.c1 >= 0 ? pool[bp.c1].score : 0.0f)
                                          + (bp.c2 >= 0 ? pool[bp.c2].score : 0.0f);
                };
                return sc(a) > sc(b);
            });
            return bp_order.emplace(nid, std::move(ord)).first->second;
        };

        std::function<bool(int, int)> ensure_k;
        auto build_deriv = [&](int nid, int bpi, int r1, int r2, Deriv& out) -> bool {
            const auto& bp = pool[nid].bps[bpi];
            std::array<float, NUM_HFEATS> fsum{};
            for (int f = 0; f < NUM_HFEATS; ++f) fsum[f] = bp.delta_feat[f];
            float tot = bp.delta_score;
            const Deriv* d1 = nullptr;
            const Deriv* d2 = nullptr;
            if (bp.c1 >= 0) {
                if (!ensure_k(bp.c1, r1 + 1)) return false;
                d1 = &kbest_cache[bp.c1][r1];
                tot += d1->score;
                for (int f = 0; f < NUM_HFEATS; ++f) fsum[f] += d1->feats[f];
            }
            if (bp.c2 >= 0) {
                if (!ensure_k(bp.c2, r2 + 1)) return false;
                d2 = &kbest_cache[bp.c2][r2];
                tot += d2->score;
                for (int f = 0; f < NUM_HFEATS; ++f) fsum[f] += d2->feats[f];
            }
            std::string str;
            if (bp.kind == 1 || bp.kind == 3) {
                str = d1->str;
            } else if (bp.kind == 2) {
                str = d1->str;
                if (!str.empty() && !d2->str.empty()) str.push_back(' ');
                str += d2->str;
            } else {
                const Rule& r = *bp.rule;
                if (r.is_oov) str = r.oov_str;
                else {
                    for (int k = 0; k < r.tlen; ++k) {
                        if (k) str.push_back(' ');
                        if (r.t[k] == NT1) str += d1->str;
                        else if (r.t[k] == NT2) str += d2->str;
                        else str += g_tgt_v.id2str[r.t[k]];
                    }
                }
            }
            out.score = tot; out.bp_idx = bpi; out.r1 = r1; out.r2 = r2;
            out.str = std::move(str); out.feats = fsum;
            return true;
        };

        // Simple per-node lazy heap state
        struct PQEnt {
            float score;
            int bp_pos, r1, r2;
            bool operator<(const PQEnt& o) const { return score < o.score; }
        };
        struct NodeKState {
            bool init = false;
            std::priority_queue<PQEnt> pq;
            std::unordered_set<uint64_t> vis;
        };
        std::unordered_map<int, NodeKState> kstate;

        ensure_k = [&](int nid, int target_k) -> bool {
            auto& vec = kbest_cache[nid];
            if (static_cast<int>(vec.size()) >= target_k) return true;
            auto& st = kstate[nid];
            const auto& ord = get_bp_order(nid);
            auto push_ent = [&](int bp_pos, int r1, int r2) {
                if (bp_pos >= static_cast<int>(ord.size())) return;
                uint64_t key = (static_cast<uint64_t>(bp_pos) << 24) | (static_cast<uint64_t>(r1) << 12) | static_cast<uint64_t>(r2);
                if (!st.vis.insert(key).second) return;
                const auto& bp = pool[nid].bps[ord[bp_pos]];
                float est = bp.delta_score;
                if (bp.c1 >= 0) {
                    if (r1 >= static_cast<int>(kbest_cache[bp.c1].size()) && !ensure_k(bp.c1, r1 + 1)) return;
                    est += kbest_cache[bp.c1][r1].score;
                }
                if (bp.c2 >= 0) {
                    if (r2 >= static_cast<int>(kbest_cache[bp.c2].size()) && !ensure_k(bp.c2, r2 + 1)) return;
                    est += kbest_cache[bp.c2][r2].score;
                }
                st.pq.push({est, bp_pos, r1, r2});
            };
            if (!st.init) {
                st.init = true;
                int seed_n = (nid == goal_id) ? static_cast<int>(ord.size()) : std::min<int>(16, static_cast<int>(ord.size()));
                for (int bi = 0; bi < seed_n; ++bi) push_ent(bi, 0, 0);
            }
            // Limit internal non-root node k-best cache size to 40 to prevent exponential blowup
            int cap_k = (nid == goal_id) ? (want_nbest * 4 + 200) : 100;
            while (static_cast<int>(vec.size()) < target_k && !st.pq.empty() && static_cast<int>(vec.size()) < cap_k) {
                PQEnt top = st.pq.top(); st.pq.pop();
                int bpi = ord[top.bp_pos];
                Deriv d;
                if (build_deriv(nid, bpi, top.r1, top.r2, d)) {
                    bool dup = false;
                    if (vec.size() < 40) {
                        for (const auto& ex : vec) if (ex.str == d.str) { dup = true; break; }
                    }
                    if (!dup) vec.push_back(std::move(d));
                }
                const auto& bp = pool[nid].bps[bpi];
                if (bp.c1 >= 0 && top.r1 + 1 < 100) push_ent(top.bp_pos, top.r1 + 1, top.r2);
                if (bp.c2 >= 0 && top.r2 + 1 < 100) push_ent(top.bp_pos, top.r1, top.r2 + 1);
            }
            return static_cast<int>(vec.size()) >= target_k;
        };

        // Pop goal derivations lazily while deduplicating target strings (handles spurious glue ambiguity!)
        {
            auto& st = kstate[goal_id];
            const auto& ord = get_bp_order(goal_id);
            auto push_g_ent = [&](int bp_pos, int r1, int r2) {
                if (bp_pos >= static_cast<int>(ord.size())) return;
                uint64_t key = (static_cast<uint64_t>(bp_pos) << 24) | (static_cast<uint64_t>(r1) << 12) | static_cast<uint64_t>(r2);
                if (!st.vis.insert(key).second) return;
                const auto& bp = pool[goal_id].bps[ord[bp_pos]];
                float est = bp.delta_score;
                if (bp.c1 >= 0) {
                    if (r1 >= static_cast<int>(kbest_cache[bp.c1].size()) && !ensure_k(bp.c1, r1 + 1)) return;
                    est += kbest_cache[bp.c1][r1].score;
                }
                st.pq.push({est, bp_pos, r1, r2});
            };
            st.init = true;
            for (int bi = 0; bi < static_cast<int>(ord.size()); ++bi) push_g_ent(bi, 0, 0);
            std::unordered_set<std::string> seen;
            int max_pops = want_nbest * 25 + 500;
            int pops = 0;
            while (static_cast<int>(out_nb->size()) < want_nbest && !st.pq.empty() && pops < max_pops) {
                PQEnt top = st.pq.top(); st.pq.pop();
                ++pops;
                int bpi = ord[top.bp_pos];
                Deriv d;
                if (build_deriv(goal_id, bpi, top.r1, top.r2, d)) {
                    if (!d.str.empty() && seen.insert(d.str).second) {
                        out_nb->push_back({std::move(d.str), d.feats});
                        out_sc->push_back(d.score);
                    }
                }
                const auto& bp = pool[goal_id].bps[bpi];
                if (bp.c1 >= 0 && top.r1 + 1 < 100) push_g_ent(top.bp_pos, top.r1 + 1, top.r2);
            }
        }
        if (out_nb->empty()) {
            std::vector<std::string> w;
            emit_1best(goal_id, pool[goal_id].best_bp, w);
            std::string s;
            for (size_t i = 0; i < w.size(); ++i) { if (i) s.push_back(' '); s += w[i]; }
            std::array<float, NUM_HFEATS> z{};
            out_nb->push_back({s, z});
            out_sc->push_back(pool[goal_id].score);
        }
        return (*out_nb)[0].first;
    };

    parallel_for_dynamic(raw_inputs.size(), num_threads, [&](size_t idx, int) {
        out_lines[idx] = decode_sent(raw_inputs[idx], src_ids[idx], nbest,
                                     nbest_res.empty() ? nullptr : &nbest_res[idx],
                                     nbest_scores.empty() ? nullptr : &nbest_scores[idx]);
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
                for (int f = 0; f < NUM_HFEATS; ++f) { if (f) nb << ' '; nb << fv[f]; }
                nb << " ||| " << nbest_scores[idx][j] << '\n';
            }
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    std::cerr << "[hiero_dec] Decoded " << raw_inputs.size() << " sents in "
              << std::chrono::duration<double>(t1 - t_load).count()
              << "s (total " << std::chrono::duration<double>(t1 - t0).count() << "s)\n";
    return 0;
}
