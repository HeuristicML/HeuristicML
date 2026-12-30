#include "lm_reader.hpp"
#include "pt_reader.hpp"
#include <omp.h>
#include <chrono>
#include <iomanip>
#include <queue>
#include <functional>
#include <set>

using namespace smt;

static constexpr int NUM_FEATS = 19;
// 0: lm
// 1: word_penalty (+len(e))
// 2: phrase_penalty (+1 per phrase)
// 3: distortion (-jump)
// 4: tm_fe
// 5: tm_ef
// 6: lex_fe
// 7: lex_ef
// 8..11: reord_fwd (m, s, dl, dr)
// 12..15: reord_bwd (m, s, dl, dr)
// 16: rare1 (count == 1)
// 17: rare2 (count == 2)
// 18: oov

struct CovMask {
    uint64_t b[4] = {0, 0, 0, 0}; // supports up to 256 tokens
    int count = 0;

    inline bool get(int i) const { return (b[i >> 6] >> (i & 63)) & 1ULL; }
    inline void set_range(int l, int r) {
        for (int i = l; i <= r; ++i) {
            uint64_t m = 1ULL << (i & 63);
            if (!(b[i >> 6] & m)) { b[i >> 6] |= m; ++count; }
        }
    }
    inline bool any_set(int l, int r) const {
        for (int i = l; i <= r; ++i) if (get(i)) return true;
        return false;
    }
    inline int first_zero(int J) const {
        for (int w = 0; w < 4; ++w) {
            uint64_t inv = ~b[w];
            if (inv) {
                int pos = (w << 6) + __builtin_ctzll(inv);
                return (pos < J) ? pos : J;
            }
        }
        return J;
    }
    inline bool operator==(const CovMask& o) const {
        return b[0] == o.b[0] && b[1] == o.b[1] && b[2] == o.b[2] && b[3] == o.b[3];
    }
    inline uint64_t hash() const {
        uint64_t h = splitmix64(b[0]);
        h = splitmix64(h ^ b[1]);
        h = splitmix64(h ^ b[2]);
        h = splitmix64(h ^ b[3]);
        return h;
    }
};

struct CandPhrase {
    std::vector<uint32_t> lm_words; // target words mapped to LM vocab (for LM scoring)
    std::vector<uint32_t> pt_words; // or raw strings index for output!
    std::vector<uint32_t> out_tok_id; // index into sentence-local output token string pool
    float log_p_fe = 0.0f;
    float log_p_ef = 0.0f;
    float log_lex_fe = 0.0f;
    float log_lex_ef = 0.0f;
    float reord_fwd[4] = {0, 0, 0, 0};
    float reord_bwd[4] = {0, 0, 0, 0};
    float rare1 = 0.0f;
    float rare2 = 0.0f;
    float oov = 0.0f;
    float internal_lm = 0.0f; // LM score assuming phrase starts fresh (for future cost)
    float base_score = 0.0f;  // dot product of non-LM, non-reord, non-dist features
};

struct StateKey {
    CovMask cov;
    int16_t prev_s;
    int16_t prev_e;
    uint32_t lm_ctx[6]; // up to LM order-1 (order<=7)
    uint8_t lm_len;
    uint64_t h;

    bool operator==(const StateKey& o) const {
        if (h != o.h || prev_s != o.prev_s || prev_e != o.prev_e || lm_len != o.lm_len) return false;
        if (!(cov == o.cov)) return false;
        for (int i = 0; i < lm_len; ++i) if (lm_ctx[i] != o.lm_ctx[i]) return false;
        return true;
    }
};

struct StateKeyHash {
    size_t operator()(const StateKey& k) const { return static_cast<size_t>(k.h); }
};

struct FeatVec {
    float f[NUM_FEATS];
    FeatVec() { std::memset(f, 0, sizeof(f)); }
    inline void add(const FeatVec& o) {
        for (int i = 0; i < NUM_FEATS; ++i) f[i] += o.f[i];
    }
    inline float dot(const float* w) const {
        float s = 0.0f;
        for (int i = 0; i < NUM_FEATS; ++i) s += f[i] * w[i];
        return s;
    }
};

struct Edge {
    int prev_node;       // -1 for BOS
    int s, e;            // source span
    int cand_idx;        // index in spans[s][e] (-1 for final EOS closing edge!)
    float edge_score;    // exact delta score of this transition
    FeatVec edge_feats;
};

struct HypNode {
    StateKey key;
    float best_score;    // best g score from BOS to this state
    float f_score;       // best_score + future_cost (for pruning)
    int best_edge_idx;   // index into edges[]
    std::vector<int> in_edges; // all incoming edge indices (capped for k-best)
    int prev_bwd_reord_idx; // stores last phrase's bwd reord[4] via best edge? Actually look up via edge!
    // Store prev phrase's bwd_reord[4] for accurate backward reordering scoring on NEXT transition
    float last_bwd[4];
};

// Optional external OOV / backoff lexicon (src_tok -> list of (tgt_toks, lp_fe, lp_ef, oov_flag))
struct BackoffCand {
    std::vector<std::string> tgt_toks;
    float log_p_fe;
    float log_p_ef;
    float log_lex_fe;
    float log_lex_ef;
    float is_oov; // 0.0 if backoff/split, 1.0 if copy
};

static std::unordered_map<std::string, std::vector<BackoffCand>> load_backoff(const std::string& path) {
    std::unordered_map<std::string, std::vector<BackoffCand>> mp;
    if (path.empty()) return mp;
    std::ifstream ifs(path);
    if (!ifs) { std::cerr << "Error opening backoff file: " << path << "\n"; std::exit(1); }
    std::string line;
    while (std::getline(ifs, line)) {
        // format: src ||| tgt_tok1 tgt_tok2 ||| lp_fe lp_ef ll_fe ll_ef is_oov
        size_t p1 = line.find(" ||| ");
        if (p1 == std::string::npos) continue;
        size_t p2 = line.find(" ||| ", p1 + 5);
        if (p2 == std::string::npos) continue;
        std::string src = line.substr(0, p1);
        std::string tgt = line.substr(p1 + 5, p2 - p1 - 5);
        std::stringstream ss(line.substr(p2 + 5));
        BackoffCand bc;
        split_ws(tgt, bc.tgt_toks);
        if (bc.tgt_toks.empty()) continue;
        bc.log_p_fe = -2.0f; bc.log_p_ef = -2.0f; bc.log_lex_fe = -2.0f; bc.log_lex_ef = -2.0f; bc.is_oov = 0.0f;
        ss >> bc.log_p_fe >> bc.log_p_ef >> bc.log_lex_fe >> bc.log_lex_ef >> bc.is_oov;
        mp[src].push_back(std::move(bc));
    }
    return mp;
}

static inline int compute_fwd_orient(const CovMask& cov, int prev_s, int prev_e, int s, int e, bool hier) {
    if (prev_e < 0) return (s == 0) ? 0 : 3; // BOS: monotone if starting at 0, else DR
    if (s == prev_e + 1) return 0; // M
    if (e == prev_s - 1) return 1; // S
    if (hier) {
        if (s > prev_e + 1) {
            int r = prev_e;
            while (r + 1 < s && cov.get(r + 1)) ++r;
            if (r == s - 1) return 0; // hier M
        }
        if (e < prev_s - 1) {
            int l = prev_s;
            while (l - 1 > e && cov.get(l - 1)) --l;
            if (l == e + 1) return 1; // hier S
        }
    }
    return (prev_e < s) ? 2 : 3; // DL if prev is left of s, DR if prev is right of e
}

static inline int compute_bwd_orient(const CovMask& cov, int prev_s, int prev_e, int s, int e, bool hier) {
    if (s == prev_e + 1) return 0; // M
    if (e == prev_s - 1) return 1; // S
    if (hier) {
        if (s > prev_e + 1) {
            int r = prev_e;
            while (r + 1 < s && cov.get(r + 1)) ++r;
            if (r == s - 1) return 0;
        }
        if (e < prev_s - 1) {
            int l = prev_s;
            while (l - 1 > e && cov.get(l - 1)) --l;
            if (l == e + 1) return 1;
        }
    }
    return (s > prev_e) ? 3 : 2; // DR if next is right of prev, DL if next is left of prev
}

struct DerivItem {
    int node;
    int rank; // k-th best at node
    float score;
    bool operator<(const DerivItem& o) const { return score < o.score; } // max-heap
};

int main(int argc, char** argv) {
    std::string pt_path, lm_path, input_path, out_1best, out_nbest, weights_str, weights_file, backoff_path;
    int stack_size = 200, ttable_limit = 20, dl = 6, nbest = 1, threads = 4, hier_reord = 1;
    int max_in_edges = 12;
    float beam_drop = -8.0f;
    float weights[NUM_FEATS] = {
        0.5f,   // 0: lm
        0.8f,   // 1: word_penalty
        0.0f,   // 2: phrase_penalty
        0.2f,   // 3: distortion (-dist)
        0.2f,   // 4: tm_fe
        0.2f,   // 5: tm_ef
        0.1f,   // 6: lex_fe
        0.1f,   // 7: lex_ef
        0.2f, 0.2f, 0.2f, 0.2f, // 8..11: reord_fwd
        0.2f, 0.2f, 0.2f, 0.2f, // 12..15: reord_bwd
        -0.1f,  // 16: rare1
        -0.05f, // 17: rare2
        -1.0f   // 18: oov
    };

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() { return std::string(argv[++i]); };
        if (a == "--pt") pt_path = next();
        else if (a == "--lm") lm_path = next();
        else if (a == "--input") input_path = next();
        else if (a == "--out") out_1best = next();
        else if (a == "--out-nbest") out_nbest = next();
        else if (a == "--weights") weights_str = next();
        else if (a == "--weights-file") weights_file = next();
        else if (a == "--backoff") backoff_path = next();
        else if (a == "--stack") stack_size = std::stoi(next());
        else if (a == "--ttable-limit") ttable_limit = std::stoi(next());
        else if (a == "--dl") dl = std::stoi(next());
        else if (a == "--nbest") nbest = std::stoi(next());
        else if (a == "--beam") beam_drop = std::stof(next());
        else if (a == "--hier-reord") hier_reord = std::stoi(next());
        else if (a == "--max-in-edges") max_in_edges = std::stoi(next());
        else if (a == "--threads") threads = std::stoi(next());
        else { std::cerr << "Unknown flag: " << a << "\n"; return 1; }
    }
    if (!weights_file.empty()) {
        std::ifstream ifs(weights_file);
        if (!ifs) { std::cerr << "Error opening weights file\n"; return 1; }
        std::getline(ifs, weights_str);
    }
    if (!weights_str.empty()) {
        std::stringstream ss(weights_str);
        std::string tok;
        int k = 0;
        while (std::getline(ss, tok, ',') && k < NUM_FEATS) {
            weights[k++] = std::stof(tok);
        }
        if (k < NUM_FEATS) {
            std::stringstream ss2(weights_str);
            k = 0;
            while (ss2 >> tok && k < NUM_FEATS) weights[k++] = std::stof(tok);
        }
    }
    float eff_scale = std::max(0.05f, weights[0] / 0.5f);
    beam_drop *= eff_scale;
    omp_set_num_threads(threads);

    auto t0 = std::chrono::steady_clock::now();
    MKNLM lm;
    lm.load(lm_path);
    PhraseTable pt;
    pt.load(pt_path);
    auto backoff = load_backoff(backoff_path);

    // Precompute PT tgt_vocab ID -> LM vocab ID mapping (O(1) lookup!)
    std::vector<uint32_t> pt2lm(pt.tgt_vocab.size(), UNK_ID);
    for (uint32_t id = 0; id < static_cast<uint32_t>(pt.tgt_vocab.size()); ++id) {
        pt2lm[id] = lm.vocab.get(pt.tgt_vocab.id2tok[id]);
    }
    int lm_ctx_max = std::max(0, lm.order - 1);

    // Read input sentences
    std::vector<std::vector<std::string>> raw_inputs;
    {
        std::ifstream ifs(input_path);
        if (!ifs) { std::cerr << "Error opening input: " << input_path << "\n"; return 1; }
        std::string line;
        while (std::getline(ifs, line)) {
            std::vector<std::string> toks;
            split_ws(line, toks);
            raw_inputs.push_back(std::move(toks));
        }
    }
    size_t N = raw_inputs.size();
    std::cerr << std::fixed << std::setprecision(2)
              << "Loaded PT+LM in " << std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count()
              << "s. Decoding " << N << " sents (stack=" << stack_size << " dl=" << dl << " nbest=" << nbest << ")...\n";

    std::vector<std::string> res_1best(N);
    std::vector<std::string> res_nbest(out_nbest.empty() ? 0 : N);
    uint64_t tot_oov = 0, tot_tok = 0, tot_tgt_tok = 0;

    auto t_dec = std::chrono::steady_clock::now();

    #pragma omp parallel for schedule(dynamic, 8) reduction(+:tot_oov,tot_tok,tot_tgt_tok)
    for (size_t sid = 0; sid < N; ++sid) {
        const auto& src_toks = raw_inputs[sid];
        int J = static_cast<int>(src_toks.size());
        if (J == 0) {
            res_1best[sid] = ".";
            if (!out_nbest.empty()) {
                res_nbest[sid] = std::to_string(sid) + " ||| . ||| 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 ||| 0\n";
            }
            continue;
        }
        if (J > 250) J = 250; // CovMask supports 256
        tot_tok += J;

        std::vector<uint32_t> src_ids(J);
        for (int j = 0; j < J; ++j) src_ids[j] = pt.src_vocab.get(src_toks[j]);

        // Local string table for output tokens (handles OOV & backoff strings cleanly)
        std::vector<std::string> local_str;
        std::unordered_map<std::string, uint32_t> local_str_id;
        auto intern_tok = [&](const std::string& s) -> uint32_t {
            auto it = local_str_id.find(s);
            if (it != local_str_id.end()) return it->second;
            uint32_t id = static_cast<uint32_t>(local_str.size());
            local_str.push_back(s);
            local_str_id[s] = id;
            return id;
        };

        // Precompute phrase candidates for every span [s, e]
        int max_pl = pt.max_phrase_len;
        std::vector<std::vector<std::vector<CandPhrase>>> spans(J);
        for (int s = 0; s < J; ++s) spans[s].resize(std::min(J, s + max_pl) - s);

        auto fill_cand_scores = [&](CandPhrase& cp) {
            // Compute internal LM score (first word unigram, subsequent words conditioned inside phrase)
            float ilm = 0.0f;
            int tl = static_cast<int>(cp.lm_words.size());
            for (int k = 0; k < tl; ++k) {
                int st = std::max(0, k - lm_ctx_max);
                ilm += lm.score(cp.lm_words[k], cp.lm_words.data() + st, k - st);
            }
            cp.internal_lm = ilm;
            cp.base_score =
                weights[0] * ilm +
                weights[1] * static_cast<float>(tl) +
                weights[2] * 1.0f +
                weights[4] * cp.log_p_fe +
                weights[5] * cp.log_p_ef +
                weights[6] * cp.log_lex_fe +
                weights[7] * cp.log_lex_ef +
                weights[16] * cp.rare1 +
                weights[17] * cp.rare2 +
                weights[18] * cp.oov;
        };

        for (int s = 0; s < J; ++s) {
            int elim = std::min(J - 1, s + max_pl - 1);
            for (int e = s; e <= elim; ++e) {
                int len = e - s + 1;
                // Check if any UNK word inside span (only skip multi-word if UNK)
                bool has_unk = false;
                for (int j = s; j <= e; ++j) if (src_ids[j] == UNK_ID) { has_unk = true; break; }
                auto& list = spans[s][e - s];
                if (!has_unk) {
                    const SrcPhraseKey* sk = pt.find(src_ids.data() + s, len);
                    if (sk != nullptr) {
                        uint32_t cnt = std::min<uint32_t>(sk->ent_end - sk->ent_off, static_cast<uint32_t>(ttable_limit) * 2);
                        list.reserve(cnt);
                        for (uint32_t idx = sk->ent_off; idx < sk->ent_off + cnt; ++idx) {
                            const PhraseEntry& pe = pt.entries[idx];
                            CandPhrase cp;
                            cp.lm_words.resize(pe.tgt_len);
                            cp.out_tok_id.resize(pe.tgt_len);
                            for (int k = 0; k < pe.tgt_len; ++k) {
                                uint32_t tid = pt.tgt_pool[pe.tgt_off + k];
                                cp.lm_words[k] = pt2lm[tid];
                                cp.out_tok_id[k] = intern_tok(pt.tgt_vocab.id2tok[tid]);
                            }
                            cp.log_p_fe = pe.log_p_fe;
                            cp.log_p_ef = pe.log_p_ef;
                            cp.log_lex_fe = pe.log_lex_fe;
                            cp.log_lex_ef = pe.log_lex_ef;
                            std::memcpy(cp.reord_fwd, pe.reord_fwd, sizeof(cp.reord_fwd));
                            std::memcpy(cp.reord_bwd, pe.reord_bwd, sizeof(cp.reord_bwd));
                            cp.rare1 = (pe.flags & 1) ? 1.0f : 0.0f;
                            cp.rare2 = (pe.flags & 2) ? 1.0f : 0.0f;
                            cp.oov = 0.0f;
                            fill_cand_scores(cp);
                            list.push_back(std::move(cp));
                        }
                        if (static_cast<int>(list.size()) > ttable_limit) {
                            std::partial_sort(list.begin(), list.begin() + ttable_limit, list.end(),
                                              [](const CandPhrase& a, const CandPhrase& b) { return a.base_score > b.base_score; });
                            list.resize(ttable_limit);
                        } else {
                            std::sort(list.begin(), list.end(),
                                      [](const CandPhrase& a, const CandPhrase& b) { return a.base_score > b.base_score; });
                        }
                    }
                }
                // Single-word OOV / backoff handling
                if (len == 1 && list.empty()) {
                    ++tot_oov;
                    auto bit = backoff.find(src_toks[s]);
                    if (bit != backoff.end()) {
                        for (const auto& bc : bit->second) {
                            CandPhrase cp;
                            for (const auto& t : bc.tgt_toks) {
                                cp.lm_words.push_back(lm.vocab.get(t));
                                cp.out_tok_id.push_back(intern_tok(t));
                            }
                            cp.log_p_fe = bc.log_p_fe;
                            cp.log_p_ef = bc.log_p_ef;
                            cp.log_lex_fe = bc.log_lex_fe;
                            cp.log_lex_ef = bc.log_lex_ef;
                            std::memcpy(cp.reord_fwd, pt.prior_fwd, sizeof(cp.reord_fwd));
                            std::memcpy(cp.reord_bwd, pt.prior_bwd, sizeof(cp.reord_bwd));
                            cp.oov = bc.is_oov;
                            fill_cand_scores(cp);
                            list.push_back(std::move(cp));
                        }
                    }
                    // Always include copy pass-through as fallback
                    if (true) {
                        CandPhrase cp;
                        cp.lm_words.push_back(lm.vocab.get(src_toks[s]));
                        cp.out_tok_id.push_back(intern_tok(src_toks[s]));
                        cp.log_p_fe = 0.0f; cp.log_p_ef = 0.0f;
                        cp.log_lex_fe = 0.0f; cp.log_lex_ef = 0.0f;
                        std::memcpy(cp.reord_fwd, pt.prior_fwd, sizeof(cp.reord_fwd));
                        std::memcpy(cp.reord_bwd, pt.prior_bwd, sizeof(cp.reord_bwd));
                        cp.oov = 1.0f;
                        fill_cand_scores(cp);
                        list.push_back(std::move(cp));
                    }
                }
                // Also optionally allow backoff for rare single-word spans with low count if present in backoff
                if (len == 1 && !list.empty() && !backoff.empty()) {
                    auto bit = backoff.find(src_toks[s]);
                    if (bit != backoff.end() && static_cast<int>(list.size()) < ttable_limit) {
                        for (const auto& bc : bit->second) {
                            if (bc.is_oov >= 0.45f) continue;
                            CandPhrase cp;
                            for (const auto& t : bc.tgt_toks) {
                                cp.lm_words.push_back(lm.vocab.get(t));
                                cp.out_tok_id.push_back(intern_tok(t));
                            }
                            cp.log_p_fe = bc.log_p_fe;
                            cp.log_p_ef = bc.log_p_ef;
                            cp.log_lex_fe = bc.log_lex_fe;
                            cp.log_lex_ef = bc.log_lex_ef;
                            std::memcpy(cp.reord_fwd, pt.prior_fwd, sizeof(cp.reord_fwd));
                            std::memcpy(cp.reord_bwd, pt.prior_bwd, sizeof(cp.reord_bwd));
                            cp.oov = bc.is_oov;
                            fill_cand_scores(cp);
                            list.push_back(std::move(cp));
                        }
                    }
                }
            }
        }

        // Precompute exact DP future cost fc[i * (J+1) + j] for contiguous spans [i, j)
        std::vector<float> fc(static_cast<size_t>(J + 1) * (J + 1), -1e20f);
        for (int i = 0; i <= J; ++i) fc[i * (J + 1) + i] = 0.0f;
        for (int l = 1; l <= J; ++l) {
            for (int i = 0; i + l <= J; ++i) {
                int j = i + l;
                float best = -1e20f;
                if (l <= max_pl && !spans[i][l - 1].empty()) {
                    best = spans[i][l - 1][0].base_score;
                    // Include expected monotone reorder bonus for accurate future cost scale
                    float ro = 0.0f;
                    for (int o = 0; o < 4; ++o) ro = std::max(ro, weights[8 + o] * spans[i][l - 1][0].reord_fwd[o]);
                    best += ro;
                }
                for (int k = i + 1; k < j; ++k) {
                    float cand = fc[i * (J + 1) + k] + fc[k * (J + 1) + j];
                    if (cand > best) best = cand;
                }
                fc[i * (J + 1) + j] = best;
            }
        }

        auto estimate_future = [&](const CovMask& cov) -> float {
            float h = 0.0f;
            int i = 0;
            while (i < J) {
                while (i < J && cov.get(i)) ++i;
                if (i >= J) break;
                int j = i;
                while (j < J && !cov.get(j)) ++j;
                h += fc[i * (J + 1) + j];
                i = j;
            }
            return h;
        };

        // Graph storage
        std::vector<HypNode> nodes;
        std::vector<Edge> edges;
        nodes.reserve(stack_size * J * 2);
        edges.reserve(stack_size * J * 10);

        std::vector<std::vector<int>> stacks(J + 1);
        std::vector<std::unordered_map<StateKey, int, StateKeyHash>> stack_maps(J + 1);

        auto make_state_key = [&](const CovMask& cov, int ps, int pe, const uint32_t* ctx, uint8_t clen) -> StateKey {
            StateKey sk;
            sk.cov = cov;
            sk.prev_s = static_cast<int16_t>(ps);
            sk.prev_e = static_cast<int16_t>(pe);
            sk.lm_len = clen;
            for (int i = 0; i < clen; ++i) sk.lm_ctx[i] = ctx[i];
            for (int i = clen; i < 6; ++i) sk.lm_ctx[i] = 0;
            uint64_t h = cov.hash();
            h = splitmix64(h ^ (static_cast<uint64_t>(static_cast<uint16_t>(ps)) << 16 | static_cast<uint16_t>(pe)));
            for (int i = 0; i < clen; ++i) h = splitmix64(h ^ ctx[i]);
            sk.h = h;
            return sk;
        };

        // Initial BOS hypothesis in stack 0
        {
            HypNode bos;
            CovMask empty_cov;
            uint32_t init_ctx[1] = {BOS_ID};
            bos.key = make_state_key(empty_cov, -1, -1, init_ctx, lm_ctx_max > 0 ? 1 : 0);
            bos.best_score = 0.0f;
            bos.f_score = estimate_future(empty_cov);
            bos.best_edge_idx = -1;
            std::memcpy(bos.last_bwd, pt.prior_bwd, sizeof(bos.last_bwd));
            nodes.push_back(std::move(bos));
            stacks[0].push_back(0);
        }

        // Track best f_score per target stack for eager threshold pruning
        std::vector<float> best_stack_f(J + 1, NEG_INF);
        best_stack_f[0] = nodes[0].f_score;

        // Expand stacks 0 .. J-1
        for (int c = 0; c < J; ++c) {
            auto& st = stacks[c];
            if (st.empty()) continue;

            // Histogram + beam pruning
            std::sort(st.begin(), st.end(), [&](int a, int b) { return nodes[a].f_score > nodes[b].f_score; });
            if (static_cast<int>(st.size()) > stack_size) st.resize(stack_size);
            float top_f = nodes[st[0]].f_score;
            float cutoff = top_f + beam_drop;
            int keep = 0;
            while (keep < static_cast<int>(st.size()) && nodes[st[keep]].f_score >= cutoff) ++keep;
            if (keep < 1) keep = 1;
            st.resize(keep);

            // Free earlier stack map no longer needed
            if (c > 0) std::unordered_map<StateKey, int, StateKeyHash>().swap(stack_maps[c - 1]);

            for (int hid : st) {
                const HypNode parent = nodes[hid]; // copy since nodes vector may realloc!
                const CovMask& cov = parent.key.cov;
                int ps = parent.key.prev_s;
                int pe = parent.key.prev_e;
                int first_uncov = cov.first_zero(J);
                if (first_uncov >= J) continue;

                // Determine valid source spans [s, e] respecting distortion limit (with deadlock fallback!)
                int s_lo = (pe < 0) ? 0 : std::max(first_uncov, pe + 1 - dl);
                int s_hi = (pe < 0) ? std::min(J - 1, dl) : std::min(J - 1, pe + 1 + dl);
                // Moses early feasibility: if jumping right past first_uncov would leave gap > dl, restrict to first_uncov
                if (s_hi > first_uncov + dl) s_hi = std::min(s_hi, first_uncov + dl);
                // Ensure we always consider covering first_uncov if range excludes it
                bool force_fallback = (s_lo > first_uncov);

                auto expand_span = [&](int s, int e) {
                    if (spans[s][e - s].empty()) return;
                    CovMask ncov = cov;
                    ncov.set_range(s, e);
                    int nc = ncov.count;
                    if (nc > J) return;
                    float h_nc = estimate_future(ncov);

                    int dist = (pe < 0) ? s : std::abs(s - (pe + 1));
                    int ofwd = compute_fwd_orient(cov, ps, pe, s, e, hier_reord != 0);
                    int obwd = (pe < 0) ? -1 : compute_bwd_orient(cov, ps, pe, s, e, hier_reord != 0);

                    const auto& cands = spans[s][e - s];
                    int limit = std::min<int>(static_cast<int>(cands.size()), ttable_limit);
                    float reord_opt = (obwd >= 0 ? weights[12 + obwd] * parent.last_bwd[obwd] : 0.0f) + weights[3] * (-static_cast<float>(dist));
                    float cand0_base = cands[0].base_score;
                    float base_prune = std::min(beam_drop * 1.5f, -6.0f * eff_scale);

                    // Precompute context buffer
                    uint32_t ctx_buf[64];
                    int base_clen = parent.key.lm_len;
                    for (int i = 0; i < base_clen; ++i) ctx_buf[i] = parent.key.lm_ctx[i];

                    for (int ci = 0; ci < limit; ++ci) {
                        const CandPhrase& cp = cands[ci];
                        if (ci > 0 && cp.base_score < cand0_base + base_prune) break;
                        // Optimistic upper bound on f_score before LM calls / hash lookup
                        if (best_stack_f[nc] > NEG_INF * 0.5f) {
                            float opt_f = parent.best_score + cp.base_score + weights[8 + ofwd] * cp.reord_fwd[ofwd] + reord_opt + h_nc + 12.0f * std::max(0.1f, weights[0]);
                            if (opt_f < best_stack_f[nc] + beam_drop) continue;
                        }
                        int tl = static_cast<int>(cp.lm_words.size());
                        // Exact LM score for cp.lm_words appended to parent.key.lm_ctx
                        float lm_lp = 0.0f;
                        int pos = base_clen;
                        for (int k = 0; k < tl; ++k) {
                            ctx_buf[pos] = cp.lm_words[k];
                            int st_i = std::max(0, pos - lm_ctx_max);
                            lm_lp += lm.score(ctx_buf[pos], ctx_buf + st_i, pos - st_i);
                            ++pos;
                        }
                        uint8_t nclen = static_cast<uint8_t>(std::min(lm_ctx_max, pos));
                        uint32_t new_ctx[6];
                        for (int i = 0; i < nclen; ++i) new_ctx[i] = ctx_buf[pos - nclen + i];

                        Edge ed;
                        ed.prev_node = hid;
                        ed.s = s;
                        ed.e = e;
                        ed.cand_idx = ci;
                        ed.edge_feats.f[0] = lm_lp;
                        ed.edge_feats.f[1] = static_cast<float>(tl);
                        ed.edge_feats.f[2] = 1.0f;
                        ed.edge_feats.f[3] = -static_cast<float>(dist);
                        ed.edge_feats.f[4] = cp.log_p_fe;
                        ed.edge_feats.f[5] = cp.log_p_ef;
                        ed.edge_feats.f[6] = cp.log_lex_fe;
                        ed.edge_feats.f[7] = cp.log_lex_ef;
                        ed.edge_feats.f[8 + ofwd] = cp.reord_fwd[ofwd];
                        if (obwd >= 0) ed.edge_feats.f[12 + obwd] = parent.last_bwd[obwd];
                        ed.edge_feats.f[16] = cp.rare1;
                        ed.edge_feats.f[17] = cp.rare2;
                        ed.edge_feats.f[18] = cp.oov;
                        ed.edge_score = ed.edge_feats.dot(weights);

                        float new_g = parent.best_score + ed.edge_score;
                        float new_f = new_g + h_nc;
                        if (best_stack_f[nc] > NEG_INF * 0.5f && new_f < best_stack_f[nc] + beam_drop) continue;
                        if (new_f > best_stack_f[nc]) best_stack_f[nc] = new_f;

                        StateKey nkey = make_state_key(ncov, s, e, new_ctx, nclen);
                        auto& smap = stack_maps[nc];
                        auto it = smap.find(nkey);
                        if (it == smap.end()) {
                            int eid = static_cast<int>(edges.size());
                            edges.push_back(ed);
                            int nid = static_cast<int>(nodes.size());
                            HypNode nn;
                            nn.key = nkey;
                            nn.best_score = new_g;
                            nn.f_score = new_f;
                            nn.best_edge_idx = eid;
                            if (nbest > 1) nn.in_edges.push_back(eid);
                            std::memcpy(nn.last_bwd, cp.reord_bwd, sizeof(nn.last_bwd));
                            nodes.push_back(std::move(nn));
                            smap[nkey] = nid;
                            stacks[nc].push_back(nid);
                        } else {
                            int nid = it->second;
                            HypNode& nn = nodes[nid];
                            int eid = -1;
                            if (new_g > nn.best_score || nbest > 1) {
                                eid = static_cast<int>(edges.size());
                                edges.push_back(ed);
                            }
                            if (new_g > nn.best_score) {
                                nn.best_score = new_g;
                                nn.f_score = new_f;
                                nn.best_edge_idx = eid;
                                std::memcpy(nn.last_bwd, cp.reord_bwd, sizeof(nn.last_bwd));
                            }
                            if (nbest > 1) {
                                if (static_cast<int>(nn.in_edges.size()) < max_in_edges) {
                                    nn.in_edges.push_back(eid);
                                } else {
                                    // Replace worst incoming edge if better
                                    int worst_i = 0;
                                    float worst_sc = nodes[edges[nn.in_edges[0]].prev_node].best_score + edges[nn.in_edges[0]].edge_score;
                                    for (int q = 1; q < static_cast<int>(nn.in_edges.size()); ++q) {
                                        const Edge& eq = edges[nn.in_edges[q]];
                                        float scq = nodes[eq.prev_node].best_score + eq.edge_score;
                                        if (scq < worst_sc) { worst_sc = scq; worst_i = q; }
                                    }
                                    if (new_g > worst_sc) nn.in_edges[worst_i] = eid;
                                }
                            }
                        }
                    }
                };

                bool expanded_any = false;
                for (int s = s_lo; s <= s_hi; ++s) {
                    if (cov.get(s)) continue;
                    int elim = std::min(J - 1, s + max_pl - 1);
                    for (int e = s; e <= elim; ++e) {
                        if (cov.get(e)) break;
                        // Avoid leaving unrecoverable hole behind first_uncov
                        if (s > first_uncov && e - first_uncov >= dl + max_pl) break;
                        if (!spans[s][e - s].empty()) {
                            expand_span(s, e);
                            expanded_any = true;
                        }
                    }
                }
                if (force_fallback || !expanded_any) {
                    int s = first_uncov;
                    int elim = std::min(J - 1, s + max_pl - 1);
                    for (int e = s; e <= elim; ++e) {
                        if (cov.get(e)) break;
                        if (!spans[s][e - s].empty()) {
                            expand_span(s, e);
                            break;
                        }
                    }
                }
            }
        }

        // Complete stack J: add EOS LM score + final distortion + final backward reordering (DR/M)
        auto& final_st = stacks[J];
        if (final_st.empty()) {
            // Emergency monotone copy fallback (should never happen!)
            std::string out;
            for (int j = 0; j < J; ++j) {
                if (j) out.push_back(' ');
                out += src_toks[j];
            }
            res_1best[sid] = out;
            if (!out_nbest.empty()) {
                res_nbest[sid] = std::to_string(sid) + " ||| " + out + " ||| 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 ||| 0\n";
            }
            continue;
        }

        // Create a single virtual goal node connected to all nodes in stack J via EOS closing edges
        int goal_id = static_cast<int>(nodes.size());
        HypNode goal;
        goal.best_score = NEG_INF;
        goal.best_edge_idx = -1;
        for (int hid : final_st) {
            const HypNode& hn = nodes[hid];
            Edge ed;
            ed.prev_node = hid;
            ed.s = J; ed.e = J; ed.cand_idx = -1;
            float eos_lm = lm.score(EOS_ID, hn.key.lm_ctx, hn.key.lm_len);
            int end_dist = std::abs(J - (hn.key.prev_e + 1));
            int obwd = (hn.key.prev_e == J - 1) ? 0 : 3; // M if ends at J-1, else DR
            ed.edge_feats.f[0] = eos_lm;
            ed.edge_feats.f[3] = -static_cast<float>(end_dist);
            ed.edge_feats.f[12 + obwd] = hn.last_bwd[obwd];
            ed.edge_score = ed.edge_feats.dot(weights);
            int eid = static_cast<int>(edges.size());
            edges.push_back(ed);
            goal.in_edges.push_back(eid);
            float sc = hn.best_score + ed.edge_score;
            if (sc > goal.best_score) { goal.best_score = sc; goal.best_edge_idx = eid; }
        }
        nodes.push_back(std::move(goal));

        // Sort incoming edges of every node (descending by prev.best_score + edge.edge_score) for lazy k-best!
        // Note: only needed if nbest > 1; for nbest == 1 just follow best_edge_idx!
        auto reconstruct_edge_words = [&](const Edge& ed, std::vector<uint32_t>& out) {
            if (ed.cand_idx < 0) return;
            const auto& toks = spans[ed.s][ed.e - ed.s][ed.cand_idx].out_tok_id;
            out.insert(out.end(), toks.begin(), toks.end());
        };

        if (nbest <= 1) {
            std::vector<int> path_edges;
            int cur = goal_id;
            while (nodes[cur].best_edge_idx >= 0) {
                int eid = nodes[cur].best_edge_idx;
                path_edges.push_back(eid);
                cur = edges[eid].prev_node;
            }
            std::reverse(path_edges.begin(), path_edges.end());
            std::vector<uint32_t> out_ids;
            for (int eid : path_edges) reconstruct_edge_words(edges[eid], out_ids);
            std::string line;
            for (size_t i = 0; i < out_ids.size(); ++i) {
                if (i) line.push_back(' ');
                line += local_str[out_ids[i]];
            }
            if (line.empty()) line = src_toks[0];
            tot_tgt_tok += out_ids.size();
            res_1best[sid] = std::move(line);
        } else {
            // Exact Huang & Chiang (2005) Algorithm 3 lazy k-best extraction over the DAG
            int n_nodes = static_cast<int>(nodes.size());
            std::vector<std::vector<int>> sorted_edges(n_nodes);
            // Lazy cache: for each node v, list of (score, edge_idx_in_sorted, prev_rank)
            struct KBestEnt { float score; int edge_id; int prev_rank; };
            std::vector<std::vector<KBestEnt>> kbest(n_nodes);
            // Clean iterative/recursive implementation without overloaded field name
            struct QItem {
                float score;
                int ei;
                int pr;
                bool operator<(const QItem& o) const { return score < o.score; }
            };
            std::vector<uint8_t> init_done(n_nodes, 0);
            std::vector<std::priority_queue<QItem>> cq(n_nodes);
            std::vector<std::vector<std::pair<int, int>>> seen_pr(n_nodes); // tiny lists!

            std::function<bool(int, int)> lazy_k = [&](int v, int k) -> bool {
                if (!init_done[v]) {
                    init_done[v] = 1;
                    if (nodes[v].in_edges.empty()) {
                        kbest[v].push_back({0.0f, -1, -1});
                        return k == 0;
                    }
                    auto& se = sorted_edges[v];
                    se = nodes[v].in_edges;
                    std::sort(se.begin(), se.end(), [&](int a, int b) {
                        float sa = nodes[edges[a].prev_node].best_score + edges[a].edge_score;
                        float sb = nodes[edges[b].prev_node].best_score + edges[b].edge_score;
                        return sa > sb;
                    });
                    for (int ei = 0; ei < static_cast<int>(se.size()); ++ei) {
                        int eid = se[ei];
                        cq[v].push({nodes[edges[eid].prev_node].best_score + edges[eid].edge_score, ei, 0});
                    }
                }
                while (static_cast<int>(kbest[v].size()) <= k) {
                    if (cq[v].empty()) return false;
                    QItem top = cq[v].top();
                    cq[v].pop();
                    int eid = sorted_edges[v][top.ei];
                    int pv = edges[eid].prev_node;
                    // Guarantee kbest[pv][top.pr] exists (if top.pr==0, best_score equals kbest[pv][0].score!)
                    if (!lazy_k(pv, top.pr)) continue;
                    kbest[v].push_back({kbest[pv][top.pr].score + edges[eid].edge_score, eid, top.pr});
                    int nr = top.pr + 1;
                    if (nr < nbest * 4 && lazy_k(pv, nr)) {
                        cq[v].push({kbest[pv][nr].score + edges[eid].edge_score, top.ei, nr});
                    }
                }
                return true;
            };

            std::unordered_map<std::string, bool> dedup;
            std::string nb_buf;
            int emitted = 0;
            int max_try = nbest * 5;
            for (int r = 0; r < max_try && emitted < nbest; ++r) {
                if (!lazy_k(goal_id, r)) break;
                // Reconstruct words + exact feature vector
                std::vector<int> path_edges;
                int cur = goal_id, cr = r;
                while (cr >= 0 && kbest[cur][cr].edge_id >= 0) {
                    const KBestEnt& ke = kbest[cur][cr];
                    path_edges.push_back(ke.edge_id);
                    cur = edges[ke.edge_id].prev_node;
                    cr = ke.prev_rank;
                }
                std::reverse(path_edges.begin(), path_edges.end());
                std::vector<uint32_t> out_ids;
                FeatVec fv;
                for (int eid : path_edges) {
                    reconstruct_edge_words(edges[eid], out_ids);
                    fv.add(edges[eid].edge_feats);
                }
                std::string hyp;
                for (size_t i = 0; i < out_ids.size(); ++i) {
                    if (i) hyp.push_back(' ');
                    hyp += local_str[out_ids[i]];
                }
                if (hyp.empty()) hyp = src_toks[0];
                if (dedup.count(hyp)) continue;
                dedup[hyp] = true;
                if (emitted == 0) {
                    res_1best[sid] = hyp;
                    tot_tgt_tok += out_ids.size();
                }
                if (!out_nbest.empty()) {
                    nb_buf += std::to_string(sid) + " ||| " + hyp + " ||| ";
                    for (int f = 0; f < NUM_FEATS; ++f) {
                        if (f) nb_buf.push_back(' ');
                        std::ostringstream oss;
                        oss << std::setprecision(6) << fv.f[f];
                        nb_buf += oss.str();
                    }
                    std::ostringstream oss;
                    oss << " ||| " << std::setprecision(7) << kbest[goal_id][r].score << " ||| ";
                    int tpos = 0;
                    bool first_al = true;
                    for (int eid : path_edges) {
                        const Edge& ed = edges[eid];
                        if (ed.cand_idx < 0) continue;
                        int tl = static_cast<int>(spans[ed.s][ed.e - ed.s][ed.cand_idx].out_tok_id.size());
                        if (!first_al) oss << ' ';
                        oss << ed.s << '-' << ed.e << ':' << tpos << '-' << (tpos + tl - 1);
                        tpos += tl;
                        first_al = false;
                    }
                    oss << "\n";
                    nb_buf += oss.str();
                }
                ++emitted;
            }
            if (emitted == 0) res_1best[sid] = src_toks[0];
            if (!out_nbest.empty()) res_nbest[sid] = std::move(nb_buf);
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
              << "Decoded " << N << " sents in " << dt << "s (" << (N / std::max(0.01, dt)) << " sents/s). "
              << "OOV=" << tot_oov << "/" << tot_tok << " (" << (100.0 * tot_oov / std::max<uint64_t>(1, tot_tok)) << "%) "
              << "len_ratio=" << ((double)tot_tgt_tok / std::max<uint64_t>(1, tot_tok)) << "\n";
    return 0;
}
