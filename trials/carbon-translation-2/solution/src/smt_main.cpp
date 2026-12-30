#include "aligner.hpp"
#include "biling_lm.hpp"
#include "compound.hpp"
#include "decoder.hpp"
#include "lm.hpp"
#include "mbr.hpp"
#include "mert.hpp"
#include "osm.hpp"
#include "phrase_table.hpp"
#include "vocab.hpp"
#include "word_classes.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <omp.h>
#include <string>
#include <vector>

static std::vector<std::vector<uint32_t>> reverse_corpus(const std::vector<std::vector<uint32_t>>& corp) {
    std::vector<std::vector<uint32_t>> rev;
    rev.reserve(corp.size());
    for (const auto& s : corp) {
        rev.emplace_back(s.rbegin(), s.rend());
    }
    return rev;
}

static void write_surface_lines(
    const std::string& out_path,
    const std::vector<std::vector<std::string>>& sents)
{
    std::ofstream out(out_path);
    if (!out) throw std::runtime_error("Cannot open output file: " + out_path);
    for (const auto& surf : sents) {
        if (surf.empty()) {
            out << ".\n";
            continue;
        }
        for (size_t i = 0; i < surf.size(); ++i) {
            if (i > 0) out << ' ';
            out << surf[i];
        }
        out << '\n';
    }
}

static void write_predictions_1best(
    const std::string& out_path,
    const std::vector<std::vector<NBestHyp>>& decoded)
{
    std::ofstream out(out_path);
    if (!out) throw std::runtime_error("Cannot open output file: " + out_path);
    for (size_t s = 0; s < decoded.size(); ++s) {
        if (decoded[s].empty() || decoded[s][0].surface.empty()) {
            out << ".\n";
            continue;
        }
        const auto& surf = decoded[s][0].surface;
        for (size_t i = 0; i < surf.size(); ++i) {
            if (i > 0) out << ' ';
            out << surf[i];
        }
        out << '\n';
    }
}

int main(int argc, char** argv) {
    std::string train_de_path = "/data/train/source.de";
    std::string train_en_path = "/data/train/reference.en";
    std::string dev_de_path   = "/data/dev/source.de";
    std::string dev_en_path   = "/data/dev/reference.en";
    std::string test_de_path  = "/data/test/source.de";
    std::string out_path      = "/output/predictions.en";
    std::string out_map_path  = "";
    int n_threads = 4;
    int mert_rounds = 3;
    bool holdout_eval_mode = false;
    std::string holdout_ref_out = "";
    bool refit_with_dev = false;
    bool use_mbr = true;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--test-de" && i + 1 < argc) test_de_path = argv[++i];
        else if (arg == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (arg == "--out-map" && i + 1 < argc) out_map_path = argv[++i];
        else if (arg == "--threads" && i + 1 < argc) n_threads = std::stoi(argv[++i]);
        else if (arg == "--mert-rounds" && i + 1 < argc) mert_rounds = std::stoi(argv[++i]);
        else if (arg == "--holdout-eval") holdout_eval_mode = true;
        else if (arg == "--holdout-ref-out" && i + 1 < argc) holdout_ref_out = argv[++i];
        else if (arg == "--no-mbr") use_mbr = false;
        else if (arg == "--mbr") use_mbr = true;
        else if (arg == "--refit-with-dev") refit_with_dev = true;
    }

    omp_set_num_threads(n_threads);
    auto now = []() { return std::chrono::steady_clock::now(); };
    auto sec = [](auto a, auto b) { return std::chrono::duration<double>(b - a).count(); };
    auto t_start = now();

    auto raw_tr_de = read_tokenized_lines(train_de_path);
    auto raw_tr_en = read_tokenized_lines(train_en_path);
    auto raw_dv_de = read_tokenized_lines(dev_de_path);
    auto raw_dv_en = read_tokenized_lines(dev_en_path);

    std::vector<std::vector<std::string>> raw_te_de;
    if (!holdout_eval_mode) {
        raw_te_de = read_tokenized_lines(test_de_path);
    }

    std::vector<std::vector<std::string>> tune_raw_de, tune_raw_en, eval_raw_de, eval_raw_en;
    if (holdout_eval_mode) {
        for (size_t s = 0; s < raw_dv_de.size(); ++s) {
            if (s % 2 == 0) {
                tune_raw_de.push_back(raw_dv_de[s]);
                tune_raw_en.push_back(raw_dv_en[s]);
            } else {
                eval_raw_de.push_back(raw_dv_de[s]);
                eval_raw_en.push_back(raw_dv_en[s]);
            }
        }
        if (!holdout_ref_out.empty()) {
            write_surface_lines(holdout_ref_out, eval_raw_en);
        }
    } else {
        tune_raw_de = raw_dv_de;
        tune_raw_en = raw_dv_en;
        eval_raw_de = raw_te_de;
    }

    DecodeConfig tune_cfg;
    tune_cfg.beam_size = 36;
    tune_cfg.max_cands_per_span = 20;
    tune_cfg.reorder_window = 12;
    tune_cfg.max_jump_dist = 14;
    tune_cfg.nbest_size = 120;
    tune_cfg.beam_margin = 2.85f;

    DecodeConfig eval_cfg = tune_cfg;
    eval_cfg.beam_size = 42;
    eval_cfg.nbest_size = 140;
    eval_cfg.beam_margin = 3.0f;

    auto weights = ExactMERT::default_weights();
    LinearBleuMBR mbr_decoder;

    {
        Vocab v_de, v_en;
        auto tr_de = encode_corpus(raw_tr_de, v_de, true);
        auto tr_en = encode_corpus(raw_tr_en, v_en, true);
        auto tune_de = encode_corpus(tune_raw_de, v_de, false);
        auto eval_de = encode_corpus(eval_raw_de, v_de, false);

        std::cerr << "[1/7] Loaded corpora in " << std::fixed << std::setprecision(2) << sec(t_start, now())
                  << "s (train=" << tr_de.size() << ", tune=" << tune_de.size() << ", eval=" << eval_de.size() << ")\n";

        auto t1 = now();
        WordClusterer cls_de, cls_en;
        UnsupervisedMorphology morph;
        #pragma omp parallel sections
        {
            #pragma omp section
            cls_de.fit(tr_de, v_de, 64, 10);
            #pragma omp section
            cls_en.fit(tr_en, v_en, 64, 10);
            #pragma omp section
            morph.fit(v_de);
        }
        auto w_given_c = cls_en.compute_word_given_class_logprob(v_en);
        std::cerr << "[2/7] Word clustering (10 sweeps) + unsupervised morphology (" << morph.interfixes.size()
                  << " interfixes, " << morph.valid_suf_pairs.size() << " suffix pairs) in " << sec(t1, now()) << "s\n";

        auto t2 = now();
        NgramLM word_lm, class_lm, r2l_word_lm, r2l_class_lm;
        {
            auto tr_en_cls   = cls_en.map_corpus(tr_en);
            auto r_tr_en     = reverse_corpus(tr_en);
            auto r_tr_en_cls = reverse_corpus(tr_en_cls);
            #pragma omp parallel sections
            {
                #pragma omp section
                word_lm.fit(tr_en, static_cast<uint32_t>(v_en.size()), 5, Vocab::ID_BOS, Vocab::ID_EOS, Vocab::ID_UNK);
                #pragma omp section
                class_lm.fit(tr_en_cls, cls_en.total_classes(), 6, WordClusterer::CLS_BOS, WordClusterer::CLS_EOS, WordClusterer::CLS_OFFSET + 63);
                #pragma omp section
                r2l_word_lm.fit(r_tr_en, static_cast<uint32_t>(v_en.size()), 5, Vocab::ID_BOS, Vocab::ID_EOS, Vocab::ID_UNK);
                #pragma omp section
                r2l_class_lm.fit(r_tr_en_cls, cls_en.total_classes(), 6, WordClusterer::CLS_BOS, WordClusterer::CLS_EOS, WordClusterer::CLS_OFFSET + 63);
            }
        }
        std::cerr << "[3/7] Built Bidirectional (L2R + R2L) 5-gram Word & 6-gram Class MKN LMs in " << sec(t2, now()) << "s\n";

        auto t3 = now();
        WordAligner aligner;
        auto aligns = aligner.train_and_align(tr_de, tr_en, cls_de, cls_en, 5, 5, n_threads, true);
        std::cerr << "[4/7] Trained bidirectional VB-Agreement HMM aligner in " << sec(t3, now()) << "s\n";

        auto t4 = now();
        BilingualTupleModel biling_model;
        OperationSequenceModel osm_model;
        #pragma omp parallel sections
        {
            #pragma omp section
            biling_model.fit(tr_de, tr_en, aligns, aligner, 4);
            #pragma omp section
            osm_model.fit(tr_de, tr_en, aligns, aligner, cls_de, cls_en, 5);
        }
        std::cerr << "[5/7] Built 4-gram Bilingual Tuple LM + 5-gram Class-Jump OSM (osm_states="
                  << osm_model.lm.nodes.size() << ") in " << sec(t4, now()) << "s\n";

        auto t5 = now();
        PhraseTable pt;
        if (refit_with_dev) {
            pt.build_query_trie({&tune_de});
            pt.extract_and_score(tr_de, tr_en, aligns, aligner, biling_model, v_de, {&tune_de}, n_threads);
        } else {
            pt.build_query_trie({&tune_de, &eval_de});
            pt.extract_and_score(tr_de, tr_en, aligns, aligner, biling_model, v_de, {&tune_de, &eval_de}, n_threads);
        }
        std::cerr << "[6/7] Extracted 3-Discount MKN contiguous (" << pt.cands.size() << ") & gappy ("
                  << pt.gappy_cands.size() << ") phrases in " << sec(t5, now()) << "s\n";

        PBSMTDecoder decoder(pt, word_lm, class_lm, r2l_word_lm, r2l_class_lm,
                             biling_model, osm_model, morph, cls_de, cls_en, w_given_c, v_de, v_en);
        std::vector<std::vector<MertCandidate>> mert_pool;
        std::vector<size_t> all_tune_idx(tune_de.size());
        for (size_t i = 0; i < tune_de.size(); ++i) all_tune_idx[i] = i;

        std::vector<std::vector<NBestHyp>> last_nbest;
        for (int r = 0; r < mert_rounds; ++r) {
            auto tr_dec = now();
            last_nbest = decoder.decode_corpus(tune_raw_de, tune_de, weights, tune_cfg, n_threads);
            double dec_s = sec(tr_dec, now());
            auto tr_opt = now();
            ExactMERT::merge_nbest_pool(mert_pool, last_nbest, tune_raw_en, n_threads);
            double before_bl = ExactMERT::eval_pool_bleu(mert_pool, weights, all_tune_idx, 1.0);
            weights = ExactMERT::optimize(mert_pool, all_tune_idx, weights, 12, 1337U + r * 97U, n_threads);
            double after_bl = ExactMERT::eval_pool_bleu(mert_pool, weights, all_tune_idx, 1.0);
            std::cerr << "  [MERT round " << (r + 1) << "/" << mert_rounds << "] tune pool BLEU: "
                      << before_bl << " -> " << after_bl
                      << " (decode=" << dec_s << "s, mert=" << sec(tr_opt, now()) << "s)\n";
        }
        std::cerr << "  Calibrated weights:";
        for (int f = 0; f < NUM_FEATS; ++f) std::cerr << " " << f << ":" << std::setprecision(3) << weights[f];
        std::cerr << std::setprecision(2) << "\n";

        if (use_mbr && !last_nbest.empty()) {
            // 2-fold out-of-fold MERT cross-validation on mert_pool so MBR calibrates on unbiased out-of-sample scores!
            std::vector<size_t> f0, f1;
            f0.reserve(tune_de.size() / 2 + 1);
            f1.reserve(tune_de.size() / 2 + 1);
            for (size_t i = 0; i < tune_de.size(); ++i) {
                if (i % 2 == 0) f0.push_back(i);
                else f1.push_back(i);
            }
            auto w_f0 = ExactMERT::optimize(mert_pool, f0, weights, 6, 7771U, n_threads);
            auto w_f1 = ExactMERT::optimize(mert_pool, f1, weights, 6, 7772U, n_threads);

            #pragma omp parallel for schedule(static)
            for (size_t s = 0; s < last_nbest.size(); ++s) {
                const auto& wf = (s % 2 == 0) ? w_f1 : w_f0;
                for (auto& h : last_nbest[s]) {
                    float sc = 0.0f;
                    for (int f = 0; f < NUM_FEATS; ++f) sc += wf[f] * h.feats[f];
                    h.model_score = sc;
                }
                std::sort(last_nbest[s].begin(), last_nbest[s].end(),
                    [](const NBestHyp& a, const NBestHyp& b) { return a.model_score > b.model_score; });
            }
            mbr_decoder.fit(last_nbest, tune_raw_en, n_threads);
        }
        std::vector<std::vector<MertCandidate>>().swap(mert_pool);
        std::vector<std::vector<NBestHyp>>().swap(last_nbest);

        if (!refit_with_dev) {
            auto t_dec = now();
            auto eval_nbest = decoder.decode_corpus(eval_raw_de, eval_de, weights, eval_cfg, n_threads);
            if (!out_map_path.empty()) write_predictions_1best(out_map_path, eval_nbest);
            if (use_mbr && mbr_decoder.enabled) {
                auto mbr_sents = mbr_decoder.decode_mbr(eval_nbest, n_threads);
                write_surface_lines(out_path, mbr_sents);
            } else {
                write_predictions_1best(out_path, eval_nbest);
            }
            std::cerr << "[7/7] Decoded eval set (" << eval_raw_de.size() << " sents) in "
                      << sec(t_dec, now()) << "s. Total elapsed: " << sec(t_start, now()) << "s\n";
            return 0;
        }
    } // Free all Stage-1 train-only models before Stage-2 train+tune refit

    auto tref = now();
    auto full_raw_de = std::move(raw_tr_de);
    auto full_raw_en = std::move(raw_tr_en);
    full_raw_de.insert(full_raw_de.end(), tune_raw_de.begin(), tune_raw_de.end());
    full_raw_en.insert(full_raw_en.end(), tune_raw_en.begin(), tune_raw_en.end());

    Vocab fv_de, fv_en;
    auto ftr_de = encode_corpus(full_raw_de, fv_de, true);
    auto ftr_en = encode_corpus(full_raw_en, fv_en, true);
    std::vector<std::vector<std::string>>().swap(full_raw_de);
    std::vector<std::vector<std::string>>().swap(full_raw_en);
    auto feval_de = encode_corpus(eval_raw_de, fv_de, false);

    WordClusterer fcls_de, fcls_en;
    UnsupervisedMorphology fmorph;
    #pragma omp parallel sections
    {
        #pragma omp section
        fcls_de.fit(ftr_de, fv_de, 64, 10);
        #pragma omp section
        fcls_en.fit(ftr_en, fv_en, 64, 10);
        #pragma omp section
        fmorph.fit(fv_de);
    }
    auto fw_given_c = fcls_en.compute_word_given_class_logprob(fv_en);

    NgramLM fword_lm, fclass_lm, fr2l_word_lm, fr2l_class_lm;
    {
        auto ftr_en_cls   = fcls_en.map_corpus(ftr_en);
        auto rftr_en      = reverse_corpus(ftr_en);
        auto rftr_en_cls  = reverse_corpus(ftr_en_cls);
        #pragma omp parallel sections
        {
            #pragma omp section
            fword_lm.fit(ftr_en, static_cast<uint32_t>(fv_en.size()), 5, Vocab::ID_BOS, Vocab::ID_EOS, Vocab::ID_UNK);
            #pragma omp section
            fclass_lm.fit(ftr_en_cls, fcls_en.total_classes(), 6, WordClusterer::CLS_BOS, WordClusterer::CLS_EOS, WordClusterer::CLS_OFFSET + 63);
            #pragma omp section
            fr2l_word_lm.fit(rftr_en, static_cast<uint32_t>(fv_en.size()), 5, Vocab::ID_BOS, Vocab::ID_EOS, Vocab::ID_UNK);
            #pragma omp section
            fr2l_class_lm.fit(rftr_en_cls, fcls_en.total_classes(), 6, WordClusterer::CLS_BOS, WordClusterer::CLS_EOS, WordClusterer::CLS_OFFSET + 63);
        }
    }

    WordAligner faligner;
    auto faligns = faligner.train_and_align(ftr_de, ftr_en, fcls_de, fcls_en, 5, 5, n_threads, true);

    BilingualTupleModel fbiling;
    OperationSequenceModel fosm;
    #pragma omp parallel sections
    {
        #pragma omp section
        fbiling.fit(ftr_de, ftr_en, faligns, faligner, 4);
        #pragma omp section
        fosm.fit(ftr_de, ftr_en, faligns, faligner, fcls_de, fcls_en, 5);
    }

    PhraseTable fpt;
    fpt.build_query_trie({&feval_de});
    fpt.extract_and_score(ftr_de, ftr_en, faligns, faligner, fbiling, fv_de, {&feval_de}, n_threads);
    std::cerr << "[Refit train+tune] completed in " << sec(tref, now()) << "s\n";

    PBSMTDecoder fdecoder(fpt, fword_lm, fclass_lm, fr2l_word_lm, fr2l_class_lm,
                          fbiling, fosm, fmorph, fcls_de, fcls_en, fw_given_c, fv_de, fv_en);
    auto t_dec = now();
    auto eval_nbest = fdecoder.decode_corpus(eval_raw_de, feval_de, weights, eval_cfg, n_threads);
    if (!out_map_path.empty()) write_predictions_1best(out_map_path, eval_nbest);
    if (use_mbr && mbr_decoder.enabled) {
        auto mbr_sents = mbr_decoder.decode_mbr(eval_nbest, n_threads);
        write_surface_lines(out_path, mbr_sents);
    } else {
        write_predictions_1best(out_path, eval_nbest);
    }
    std::cerr << "[7/7] Decoded eval set (" << eval_raw_de.size() << " sents) in "
              << sec(t_dec, now()) << "s. Total elapsed: " << sec(t_start, now()) << "s\n";
    return 0;
}
