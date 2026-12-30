#include "common.hpp"
#include "word_classes.hpp"
#include "compound.hpp"
#include "aligner.hpp"
#include "bilingual_lm.hpp"
#include "lm.hpp"
#include "phrasetable.hpp"
#include "decoder.hpp"
#include "mert.hpp"
#include <filesystem>

using namespace smt;

struct AppArgs {
    std::string train_src = "/data/train/source.de";
    std::string train_tgt = "/data/train/reference.en";
    std::string tune_src = "";
    std::string tune_tgt = "";
    std::string test_src = "/data/dev/source.de";
    std::string out_path = "/output/predictions.en";
    std::string out_map_path = "";

    bool auto_split_train = false;
    int auto_tune_size = 2500;
    bool fold_tune_for_test = false;

    int threads = 4;
    int src_classes = 64;
    int tgt_classes = 80;
    int split_max_train_cnt = 0;
    bool enable_gappy = true;
    bool use_mbr = true;

    int model1_iters = 5;
    int hmm_iters = 5;
    int mert_rounds = 5;
    int tune_beam = 28;
    int tune_nbest = 100;
    int test_beam = 52;
    int test_nbest = 140;
    int dist_limit = 9;
};

static AppArgs parse_args(int argc, char** argv) {
    AppArgs a;
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        auto nxt = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << k << "\n";
                std::exit(1);
            }
            return argv[++i];
        };
        if (k == "--train-src") a.train_src = nxt();
        else if (k == "--train-tgt") a.train_tgt = nxt();
        else if (k == "--tune-src") a.tune_src = nxt();
        else if (k == "--tune-tgt") a.tune_tgt = nxt();
        else if (k == "--test-src") a.test_src = nxt();
        else if (k == "--out") a.out_path = nxt();
        else if (k == "--out-map") a.out_map_path = nxt();
        else if (k == "--auto-split-train") a.auto_split_train = (std::stoi(nxt()) != 0);
        else if (k == "--auto-tune-size") a.auto_tune_size = std::stoi(nxt());
        else if (k == "--fold-tune") a.fold_tune_for_test = (std::stoi(nxt()) != 0);
        else if (k == "--threads") a.threads = std::stoi(nxt());
        else if (k == "--src-classes") a.src_classes = std::stoi(nxt());
        else if (k == "--tgt-classes") a.tgt_classes = std::stoi(nxt());
        else if (k == "--split-compounds") a.split_max_train_cnt = std::stoi(nxt());
        else if (k == "--gappy") a.enable_gappy = (std::stoi(nxt()) != 0);
        else if (k == "--mbr") a.use_mbr = (std::stoi(nxt()) != 0);
        else if (k == "--m1-iters") a.model1_iters = std::stoi(nxt());
        else if (k == "--hmm-iters") a.hmm_iters = std::stoi(nxt());
        else if (k == "--mert-rounds") a.mert_rounds = std::stoi(nxt());
        else if (k == "--tune-beam") a.tune_beam = std::stoi(nxt());
        else if (k == "--tune-nbest") a.tune_nbest = std::stoi(nxt());
        else if (k == "--test-beam") a.test_beam = std::stoi(nxt());
        else if (k == "--test-nbest") a.test_nbest = std::stoi(nxt());
        else if (k == "--dist-limit") a.dist_limit = std::stoi(nxt());
        else {
            std::cerr << "Unknown argument: " << k << "\n";
            std::exit(1);
        }
    }
    return a;
}

static std::vector<std::vector<std::string>> apply_compound_splitter(
    const std::vector<std::vector<std::string>>& sents,
    const Vocab& raw_train_vocab,
    const StatisticalCompoundSplitter& splitter,
    int max_train_cnt,
    size_t& split_count_out) {

    split_count_out = 0;
    if (max_train_cnt < 0) return sents;

    std::vector<std::vector<std::string>> out;
    out.reserve(sents.size());
    for (const auto& s : sents) {
        std::vector<std::string> ns;
        ns.reserve(s.size() + 4);
        for (const auto& w : s) {
            WordId id = raw_train_vocab.lookup(w);
            uint32_t cnt = (id == UNK_ID) ? 0 : raw_train_vocab.count(id);
            if (static_cast<int>(cnt) <= max_train_cnt) {
                auto parts = splitter.split_word(w, cnt);
                if (!parts.empty()) {
                    for (auto& p : parts) ns.push_back(std::move(p));
                    ++split_count_out;
                    continue;
                }
            }
            ns.push_back(w);
        }
        out.push_back(std::move(ns));
    }
    return out;
}

struct BuiltModels {
    Vocab src_vocab;
    Vocab tgt_vocab;
    WordClusterer src_cls;
    WordClusterer tgt_cls;
    ModifiedKneserNeyLM<7> word_lm;
    ModifiedKneserNeyLM<7> class_lm;
    WordAligner aligner;
    BilingualModelSuite bi_suite;
    StatisticalMorphBackoff morph_backoff;
    PhraseTable pt;
};

static void fit_models(
    BuiltModels& m,
    const std::vector<std::vector<std::string>>& train_src_str,
    const std::vector<std::vector<std::string>>& train_tgt_str,
    const std::vector<std::vector<std::string>>& extra_src_to_intern,
    const std::vector<std::vector<std::string>>& extra_tgt_to_intern,
    const std::vector<std::vector<std::string>>& needed_src_for_pt_a,
    const std::vector<std::vector<std::string>>& needed_src_for_pt_b,
    const AppArgs& args) {

    size_t N = train_src_str.size();
    std::vector<std::vector<WordId>> train_src_ids(N), train_tgt_ids(N);

    for (size_t i = 0; i < N; ++i) {
        train_src_ids[i].reserve(train_src_str[i].size());
        for (const auto& w : train_src_str[i]) train_src_ids[i].push_back(m.src_vocab.add(w));
        train_tgt_ids[i].reserve(train_tgt_str[i].size());
        for (const auto& w : train_tgt_str[i]) train_tgt_ids[i].push_back(m.tgt_vocab.add(w));
    }

    size_t V_train_src = m.src_vocab.size();
    size_t V_train_tgt = m.tgt_vocab.size();

    auto tc0 = std::chrono::steady_clock::now();
    #pragma omp parallel sections
    {
        #pragma omp section
        { m.src_cls.fit(train_src_ids, m.src_vocab, args.src_classes, 12000, 6); }
        #pragma omp section
        { m.tgt_cls.fit(train_tgt_ids, m.tgt_vocab, args.tgt_classes, 12000, 6); }
    }
    std::cerr << "[Clusters] Fit " << args.src_classes << " src & " << args.tgt_classes
              << " tgt classes in " << elapsed_sec(tc0) << "s\n";

    std::vector<std::vector<WordId>> train_tgt_cls_ids(N);
    for (size_t i = 0; i < N; ++i) {
        train_tgt_cls_ids[i].resize(train_tgt_ids[i].size());
        for (size_t j = 0; j < train_tgt_ids[i].size(); ++j) {
            train_tgt_cls_ids[i][j] = static_cast<WordId>(m.tgt_cls.cls(train_tgt_ids[i][j]));
        }
    }

    #pragma omp parallel sections
    {
        #pragma omp section
        { m.word_lm.fit(train_tgt_ids, V_train_tgt, 5); }
        #pragma omp section
        { m.class_lm.fit(train_tgt_cls_ids, static_cast<size_t>(m.tgt_cls.num_classes), 7); }
    }
    std::vector<std::vector<WordId>>().swap(train_tgt_cls_ids);

    auto alignments = m.aligner.train_and_align(
        train_src_ids, train_tgt_ids, V_train_src, V_train_tgt,
        m.src_cls, m.tgt_cls, args.model1_iters, args.hmm_iters);

    // Fit Bilingual 4-gram Lexical LM & 6-gram OSM Class-Jump LM + Statistical Suffix Paradigms
    m.bi_suite.fit(train_src_ids, train_tgt_ids, alignments, m.aligner.lex_ef, m.src_cls, m.tgt_cls);
    m.morph_backoff.fit(m.src_vocab, V_train_src, m.aligner.lex_ef);
    std::cerr << "[MorphBackoff] Discovered " << m.morph_backoff.rules.size()
              << " bilingual-verified inflectional suffix paradigm pairs\n";

    auto intern_src_batch = [&](const std::vector<std::vector<std::string>>& batch) {
        for (const auto& s : batch) {
            for (const auto& w : s) {
                m.src_vocab.intern_oov(w);
                m.tgt_vocab.intern_oov(w);
            }
        }
    };
    intern_src_batch(extra_src_to_intern);
    intern_src_batch(needed_src_for_pt_a);
    intern_src_batch(needed_src_for_pt_b);
    for (const auto& s : extra_tgt_to_intern) {
        for (const auto& w : s) m.tgt_vocab.intern_oov(w);
    }

    std::vector<std::vector<WordId>> needed_ids;
    needed_ids.reserve(needed_src_for_pt_a.size() + needed_src_for_pt_b.size());
    for (const auto* batch_ptr : {&needed_src_for_pt_a, &needed_src_for_pt_b}) {
        for (const auto& s : *batch_ptr) {
            std::vector<WordId> ids;
            ids.reserve(s.size());
            for (const auto& w : s) ids.push_back(m.src_vocab.lookup(w));
            needed_ids.push_back(std::move(ids));
        }
    }

    m.pt.enable_gappy = args.enable_gappy;
    m.pt.extract_and_score(train_src_ids, train_tgt_ids, alignments,
                           m.aligner.lex_ef, m.aligner.lex_fe,
                           m.src_cls, m.tgt_cls, m.word_lm, m.class_lm,
                           m.bi_suite, m.src_vocab, V_train_src,
                           m.tgt_vocab, m.morph_backoff, needed_ids);
}

int main(int argc, char** argv) {
    auto t_start = std::chrono::steady_clock::now();
    AppArgs args = parse_args(argc, argv);
    omp_set_num_threads(std::max(1, args.threads));

    std::cerr << "=== Statistical Phrase, Gappy-Bracket & Bilingual-OSM MT Engine (threads=" << args.threads << ") ===\n";

    auto raw_train_src = read_tokenized_lines(args.train_src);
    auto raw_train_tgt = read_tokenized_lines(args.train_tgt);
    if (raw_train_src.size() != raw_train_tgt.size() || raw_train_src.empty()) {
        std::cerr << "ERROR: Train bitext size mismatch or empty!\n";
        return 1;
    }

    std::vector<std::vector<std::string>> subtrain_src, subtrain_tgt;
    std::vector<std::vector<std::string>> tune_src, tune_tgt;

    if (args.auto_split_train) {
        size_t total = raw_train_src.size();
        int n_blocks = 14;
        int block_len = std::max(100, args.auto_tune_size / n_blocks);
        std::vector<uint8_t> is_tune(total, 0);
        for (int b = 0; b < n_blocks; ++b) {
            size_t center = static_cast<size_t>((b + 0.5) * static_cast<double>(total) / n_blocks);
            size_t st = (center > static_cast<size_t>(block_len / 2)) ? (center - block_len / 2) : 0;
            size_t en = std::min(total, st + static_cast<size_t>(block_len));
            for (size_t i = st; i < en; ++i) is_tune[i] = 1;
        }
        for (size_t i = 0; i < total; ++i) {
            if (is_tune[i]) {
                tune_src.push_back(std::move(raw_train_src[i]));
                tune_tgt.push_back(std::move(raw_train_tgt[i]));
            } else {
                subtrain_src.push_back(std::move(raw_train_src[i]));
                subtrain_tgt.push_back(std::move(raw_train_tgt[i]));
            }
        }
        std::cerr << "[Data] Auto-split train into " << subtrain_src.size()
                  << " subtrain + " << tune_src.size() << " contiguous-block tune segments\n";
    } else {
        subtrain_src = std::move(raw_train_src);
        subtrain_tgt = std::move(raw_train_tgt);
        if (!args.tune_src.empty() && !args.tune_tgt.empty()) {
            tune_src = read_tokenized_lines(args.tune_src);
            tune_tgt = read_tokenized_lines(args.tune_tgt);
        }
        std::cerr << "[Data] Loaded " << subtrain_src.size() << " train + "
                  << tune_src.size() << " tune segments\n";
    }

    auto test_src = read_tokenized_lines(args.test_src);
    std::cerr << "[Data] Loaded " << test_src.size() << " test segments from " << args.test_src << "\n";

    Vocab raw_src_v, raw_tgt_v;
    for (const auto& s : subtrain_src) for (const auto& w : s) raw_src_v.add(w);
    for (const auto& s : subtrain_tgt) for (const auto& w : s) raw_tgt_v.add(w);

    StatisticalCompoundSplitter splitter;
    if (args.split_max_train_cnt >= 0) {
        splitter.fit(raw_src_v, &raw_tgt_v);
    }

    size_t sp_tr = 0, sp_tu = 0, sp_te = 0;
    auto proc_train_src = apply_compound_splitter(subtrain_src, raw_src_v, splitter, args.split_max_train_cnt, sp_tr);
    auto proc_tune_src  = apply_compound_splitter(tune_src,     raw_src_v, splitter, args.split_max_train_cnt, sp_tu);
    auto proc_test_src  = apply_compound_splitter(test_src,     raw_src_v, splitter, args.split_max_train_cnt, sp_te);
    if (args.split_max_train_cnt >= 0) {
        std::cerr << "[Compound] Learned " << splitter.num_infixes()
                  << " empirical linking patterns; split counts: train=" << sp_tr
                  << ", tune=" << sp_tu << ", test=" << sp_te << "\n";
    }

    auto models = std::make_unique<BuiltModels>();
    fit_models(*models, proc_train_src, subtrain_tgt,
               {}, tune_tgt,
               proc_tune_src,
               args.fold_tune_for_test ? std::vector<std::vector<std::string>>{} : proc_test_src,
               args);

    ExactMertOptimizer::WeightVec best_weights = ExactMertOptimizer::default_initial_weights();
    if (!proc_tune_src.empty() && args.mert_rounds > 0) {
        // If tune set exceeds 3000 segments (e.g. full /data/dev = 7283), deterministically stride-sample ~3000 segments
        // across all talks so MERT stays fast (~180s) while covering 100% of talks evenly!
        std::vector<std::vector<WordId>> tune_src_ids;
        std::vector<std::vector<WordId>> tune_ref_ids;
        size_t max_mert_sents = 3000;
        size_t total_tu = proc_tune_src.size();
        for (size_t i = 0; i < total_tu; ++i) {
            if (total_tu > max_mert_sents) {
                // Bresenham even subsampling of exactly max_mert_sents items
                if (((i * max_mert_sents) / total_tu) == (((i + 1) * max_mert_sents) / total_tu)) continue;
            }
            std::vector<WordId> sids, rids;
            for (const auto& w : proc_tune_src[i]) sids.push_back(models->src_vocab.lookup(w));
            for (const auto& w : tune_tgt[i]) rids.push_back(models->tgt_vocab.lookup(w));
            tune_src_ids.push_back(std::move(sids));
            tune_ref_ids.push_back(std::move(rids));
        }

        PhraseDecoder tune_decoder(models->pt, models->word_lm, models->class_lm,
                                   models->bi_suite, models->src_cls, models->tgt_cls,
                                   models->src_vocab, models->tgt_vocab);
        best_weights = ExactMertOptimizer::run_mert(
            tune_decoder, tune_src_ids, tune_ref_ids,
            args.mert_rounds, args.tune_beam, args.tune_nbest);

        std::cerr << "[MERT] Calibrated weights:";
        for (int f = 0; f < NUM_FEATURES; ++f) {
            std::cerr << " f" << f << "=" << std::fixed << std::setprecision(3) << best_weights[f];
        }
        std::cerr << "\n";
    }

    if (args.fold_tune_for_test && !tune_src.empty()) {
        std::cerr << "[FoldTune] Re-fitting final tables & LMs on combined train+tune ("
                  << (subtrain_src.size() + tune_src.size()) << " pairs) with calibrated weights...\n";
        models.reset();
        auto combined_src = std::move(subtrain_src);
        auto combined_tgt = std::move(subtrain_tgt);
        combined_src.insert(combined_src.end(), tune_src.begin(), tune_src.end());
        combined_tgt.insert(combined_tgt.end(), tune_tgt.begin(), tune_tgt.end());

        Vocab full_raw_sv, full_raw_tv;
        for (const auto& s : combined_src) for (const auto& w : s) full_raw_sv.add(w);
        for (const auto& s : combined_tgt) for (const auto& w : s) full_raw_tv.add(w);
        StatisticalCompoundSplitter full_splitter;
        if (args.split_max_train_cnt >= 0) full_splitter.fit(full_raw_sv, &full_raw_tv);

        size_t sp_c = 0, sp_t2 = 0;
        proc_train_src = apply_compound_splitter(combined_src, full_raw_sv, full_splitter, args.split_max_train_cnt, sp_c);
        proc_test_src  = apply_compound_splitter(test_src,     full_raw_sv, full_splitter, args.split_max_train_cnt, sp_t2);

        models = std::make_unique<BuiltModels>();
        fit_models(*models, proc_train_src, combined_tgt,
                   {}, {},
                   proc_test_src, {},
                   args);
    }

    auto td0 = std::chrono::steady_clock::now();
    size_t T = proc_test_src.size();
    std::vector<std::vector<WordId>> test_src_ids(T);
    for (size_t i = 0; i < T; ++i) {
        test_src_ids[i].reserve(proc_test_src[i].size());
        for (const auto& w : proc_test_src[i]) {
            test_src_ids[i].push_back(models->src_vocab.lookup(w));
        }
    }

    PhraseDecoder test_decoder(models->pt, models->word_lm, models->class_lm,
                               models->bi_suite, models->src_cls, models->tgt_cls,
                               models->src_vocab, models->tgt_vocab);
    DecoderConfig test_cfg;
    test_cfg.beam_size = args.test_beam;
    test_cfg.distortion_limit = args.dist_limit;
    test_cfg.nbest_size = args.use_mbr ? args.test_nbest : 1;
    test_cfg.use_mbr = args.use_mbr;
    test_cfg.mbr_scale = 1.0;

    auto words_to_line = [&](const std::vector<WordId>& words, size_t sent_i) -> std::string {
        std::string line;
        for (WordId wid : words) {
            if (wid == EPS_ID || wid == BOS_ID || wid == EOS_ID || wid == GAP_ID) continue;
            const std::string& tok = models->tgt_vocab.str(wid);
            if (tok.empty() || tok == "<unk>" || tok == "<eps>") continue;
            if (!line.empty()) line.push_back(' ');
            line += tok;
        }
        if (line.empty()) {
            line = (!test_src[sent_i].empty()) ? test_src[sent_i][0] : ".";
        }
        return line;
    };

    std::vector<std::string> predictions(T);
    std::vector<std::string> map_predictions(args.out_map_path.empty() ? 0 : T);
    #pragma omp parallel for schedule(dynamic, 8)
    for (size_t i = 0; i < T; ++i) {
        auto cands = test_decoder.decode_nbest(test_src_ids[i], best_weights, test_cfg, false);
        if (!args.out_map_path.empty()) {
            map_predictions[i] = cands.empty() ? words_to_line({}, i) : words_to_line(cands[0].words, i);
        }
        if (args.use_mbr && cands.size() >= 3) {
            PhraseDecoder::apply_mbr_reranking(cands, test_cfg.mbr_scale);
            predictions[i] = words_to_line(cands[0].words, i);
        } else {
            predictions[i] = cands.empty() ? words_to_line({}, i) : words_to_line(cands[0].words, i);
        }
    }

    std::cerr << "[Decode] Translated " << T << " test segments in " << elapsed_sec(td0) << "s\n";

    std::filesystem::path out_p(args.out_path);
    if (out_p.has_parent_path()) {
        std::filesystem::create_directories(out_p.parent_path());
    }
    std::ofstream out_f(args.out_path, std::ios::binary);
    if (!out_f) {
        std::cerr << "ERROR: Cannot open output path " << args.out_path << "\n";
        return 1;
    }
    for (size_t i = 0; i < T; ++i) {
        out_f << predictions[i] << '\n';
    }
    out_f.close();
    if (!args.out_map_path.empty()) {
        std::ofstream mf(args.out_map_path, std::ios::binary);
        for (size_t i = 0; i < T; ++i) mf << map_predictions[i] << '\n';
    }

    std::cerr << "=== Done in " << elapsed_sec(t_start) << "s. Wrote " << T
              << " lines to " << args.out_path << " ===\n";
    return 0;
}
