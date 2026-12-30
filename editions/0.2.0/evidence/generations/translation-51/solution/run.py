import argparse
import os
from collections import defaultdict, Counter
import math
import pickle

MODEL_PATH = os.path.join('/work', 'mt_model.pkl')
MAX_NGRAM_ORDER = 4


class StupidBackoffLM:
    """Simple n-gram LM with stupid backoff (no neural nets, no gradients)."""

    def __init__(self):
        self.word2id = {}
        self.id2word = []
        self.counts = {n: defaultdict(int) for n in range(1, MAX_NGRAM_ORDER + 1)}
        self.total_unigrams = 0
        self.alpha = 0.4
        # special tokens
        self.bos = self._get_id('<s>')
        self.eos = self._get_id('</s>')
        self.unk = self._get_id('<unk>')

    # --- vocab helpers ---
    def _get_id(self, w: str) -> int:
        if w in self.word2id:
            return self.word2id[w]
        idx = len(self.id2word)
        self.word2id[w] = idx
        self.id2word.append(w)
        return idx

    def encode(self, w: str) -> int:
        return self.word2id.get(w, self.unk)

    # --- training ---
    def train_sentence(self, tokens):
        """Update counts from a single tokenized sentence (list of str)."""
        ids = [self.bos] + [self._get_id(t) for t in tokens] + [self.eos]
        L = len(ids)
        for i, w in enumerate(ids):
            self.counts[1][(w,)] += 1
            self.total_unigrams += 1
            if i >= 1:
                self.counts[2][(ids[i - 1], ids[i])] += 1
            if i >= 2:
                self.counts[3][(ids[i - 2], ids[i - 1], ids[i])] += 1
            if i >= 3:
                self.counts[4][(ids[i - 3], ids[i - 2], ids[i - 1], ids[i])] += 1

    def finalize(self):
        # No extra work for stupid backoff
        pass

    # --- scoring ---
    def _sb_prob(self, hist_ids, w_id):
        """Return log P(w | hist) using stupid backoff.

        hist_ids: tuple of previous word ids, most recent last, length <=3.
        """
        # back off from 4-gram to unigram
        for order in range(MAX_NGRAM_ORDER, 0, -1):
            if order == 1:
                ngram = (w_id,)
                count_ng = self.counts[1].get(ngram, 0)
                if count_ng > 0:
                    p = count_ng / max(1, self.total_unigrams)
                    backoff_pow = MAX_NGRAM_ORDER - 1
                    return math.log((self.alpha ** backoff_pow) * p)
                break
            hist_len = order - 1
            if len(hist_ids) < hist_len:
                continue
            hist = tuple(hist_ids[-hist_len:])
            ngram = hist + (w_id,)
            count_ng = self.counts[order].get(ngram, 0)
            if count_ng == 0:
                continue
            count_hist = self.counts[order - 1].get(hist, 0)
            if count_hist == 0:
                continue
            p = count_ng / count_hist
            backoff_pow = MAX_NGRAM_ORDER - order
            return math.log((self.alpha ** backoff_pow) * p)
        # unseen: very small probability
        return math.log(1.0 / (self.total_unigrams + 1.0)) - 10.0

    def score_tokens(self, hist_ids, tokens):
        """Score a sequence of token strings, returning (logprob, new_hist_ids)."""
        logp = 0.0
        hist = list(hist_ids)
        for t in tokens:
            wid = self.encode(t)
            lp = self._sb_prob(hist, wid)
            logp += lp
            hist.append(wid)
            if len(hist) > MAX_NGRAM_ORDER - 1:
                hist = hist[-(MAX_NGRAM_ORDER - 1):]
        return logp, tuple(hist)

    def score_eos(self, hist_ids):
        return self.score_tokens(hist_ids, [self.id2word[self.eos]])


class PhraseTable:
    """Phrase translation table.

    During training: table[src_phrase][tgt_phrase] = count
    After finalize(): table[src_phrase] = list of (tgt_phrase_ids_list, log_p)
    where tgt_phrase_ids_list are target word ids.
    """

    def __init__(self):
        self.table = {}  # src_phrase -> dict or finalized list

    def add(self, src_phrase, tgt_phrase, count):
        if src_phrase not in self.table:
            self.table[src_phrase] = defaultdict(int)
        self.table[src_phrase][tgt_phrase] += count

    def finalize(self, min_count=1, max_translations=50):
        final = {}
        for src_phrase, tgt_dict in self.table.items():
            items = [(tp, c) for tp, c in tgt_dict.items() if c >= min_count]
            if not items:
                continue
            items.sort(key=lambda x: x[1], reverse=True)
            if len(items) > max_translations:
                items = items[:max_translations]
            total = sum(c for _, c in items)
            opts = []
            for tp, c in items:
                prob = c / total
                log_p = math.log(prob)
                opts.append((list(tp), log_p))  # keep target as list of ids
            final[src_phrase] = opts
        self.table = final

    def get(self, src_phrase):
        return self.table.get(src_phrase)


def train_models():
    """Train lexical model, phrase table, and LM on /data/train.

    Only count-based statistics and heuristic alignment are used.
    """
    train_src = '/data/train/source.de'
    train_trg = '/data/train/reference.en'

    # --- vocab & co-occurrence structures ---
    src_word2id = {}
    src_id2word = []

    def get_src_id(w: str) -> int:
        if w in src_word2id:
            return src_word2id[w]
        idx = len(src_id2word)
        src_word2id[w] = idx
        src_id2word.append(w)
        return idx

    # target vocab comes from LM
    lm = StupidBackoffLM()
    trg_word2id = lm.word2id
    trg_id2word = lm.id2word

    def get_trg_id(w: str) -> int:
        if w in trg_word2id:
            return trg_word2id[w]
        idx = len(trg_id2word)
        trg_word2id[w] = idx
        trg_id2word.append(w)
        return idx

    # lexical co-occurrence: src_id -> Counter(trg_id)
    lex_counts = defaultdict(Counter)

    # --- first pass: build vocab, LM, lexical co-occurrence ---
    with open(train_src, 'r', encoding='utf-8') as fs, open(train_trg, 'r', encoding='utf-8') as ft:
        for s_line, t_line in zip(fs, ft):
            s_line = s_line.strip()
            t_line = t_line.strip()
            if not s_line or not t_line:
                continue
            s_tokens = s_line.split()
            t_tokens = t_line.split()

            s_ids = [get_src_id(w) for w in s_tokens]
            t_ids = [get_trg_id(w) for w in t_tokens]

            # LM counts
            lm.train_sentence(t_tokens)

            # word co-occurrence counts
            for sid in s_ids:
                cnt = lex_counts[sid]
                for tid in t_ids:
                    cnt[tid] += 1

    lm.finalize()

    # --- lexical probabilities with pruning ---
    MIN_LEX_COUNT = 2
    MAX_LEX_E = 50
    lex_probs = {}
    for f_id, counter in lex_counts.items():
        items = [(e_id, c) for e_id, c in counter.items() if c >= MIN_LEX_COUNT]
        if not items:
            continue
        items.sort(key=lambda x: x[1], reverse=True)
        if len(items) > MAX_LEX_E:
            items = items[:MAX_LEX_E]
        total = sum(c for _, c in items)
        probs = {e_id: c / total for e_id, c in items}
        lex_probs[f_id] = probs

    # --- helper: phrase extraction from hard alignments ---
    def extract_phrases(s_ids, t_ids, aligned_src, aligned_trg, max_src_len=3, max_trg_len=3):
        J = len(s_ids)
        I = len(t_ids)
        phrases = []
        if not any(aligned_src[j] for j in range(J)):
            return phrases

        for j1 in range(J):
            for j2 in range(j1, min(J, j1 + max_src_len)):
                # compute min/max aligned targets for this span
                i_min = I
                i_max = -1
                aligned_any = False
                for j in range(j1, j2 + 1):
                    if aligned_src[j]:
                        aligned_any = True
                        i_min = min(i_min, min(aligned_src[j]))
                        i_max = max(i_max, max(aligned_src[j]))
                if not aligned_any:
                    continue

                # check consistency: no alignment from outside [j1,j2] into [i_min,i_max]
                inconsistent = False
                for j in range(J):
                    if j1 <= j <= j2:
                        continue
                    for i in aligned_src[j]:
                        if i_min <= i <= i_max:
                            inconsistent = True
                            break
                    if inconsistent:
                        break
                if inconsistent:
                    continue

                # expand target span with unaligned neighbors
                i1 = i_min
                while i1 > 0 and not aligned_trg[i1 - 1] and (i_max - (i1 - 1) + 1) <= max_trg_len:
                    i1 -= 1
                i2 = i_max
                while i2 < I - 1 and not aligned_trg[i2 + 1] and ((i2 + 1) - i1 + 1) <= max_trg_len:
                    i2 += 1

                # enumerate all allowed target spans containing [i_min, i_max]
                max_start = min(i_min, i2 - max_trg_len + 1)
                for start in range(i1, max_start + 1):
                    end_min = max(i_max, start)
                    end_max = min(i2, start + max_trg_len - 1)
                    for end in range(end_min, end_max + 1):
                        src_phrase = tuple(s_ids[j1:j2 + 1])
                        tgt_phrase = tuple(t_ids[start:end + 1])
                        phrases.append((src_phrase, tgt_phrase))
        return phrases

    # --- second pass: build alignments & phrase counts ---
    phrase_counts = PhraseTable()
    EPS = 1e-9
    NULL_LOGP = math.log(1e-4)  # score threshold for aligning to NULL (unaligned target)

    with open(train_src, 'r', encoding='utf-8') as fs, open(train_trg, 'r', encoding='utf-8') as ft:
        for s_line, t_line in zip(fs, ft):
            s_line = s_line.strip()
            t_line = t_line.strip()
            if not s_line or not t_line:
                continue
            s_tokens = s_line.split()
            t_tokens = t_line.split()
            s_ids = [src_word2id[w] for w in s_tokens]
            t_ids = [trg_word2id[w] for w in t_tokens]
            J = len(s_ids)
            I = len(t_ids)
            if J == 0 or I == 0:
                continue

            aligned_src = [set() for _ in range(J)]
            aligned_trg = [set() for _ in range(I)]

            # Viterbi alignment target->source (including implicit NULL)
            for i, tid in enumerate(t_ids):
                best_j = -1
                best_lp = NULL_LOGP
                for j, sid in enumerate(s_ids):
                    probs = lex_probs.get(sid)
                    if probs is not None:
                        p = probs.get(tid, EPS)
                    else:
                        p = EPS
                    lp = math.log(p)
                    if lp > best_lp:
                        best_lp = lp
                        best_j = j
                if best_j >= 0:
                    aligned_src[best_j].add(i)
                    aligned_trg[i].add(best_j)

            phrases = extract_phrases(s_ids, t_ids, aligned_src, aligned_trg)
            for sp, tp in phrases:
                phrase_counts.add(sp, tp, 1)

    phrase_counts.finalize(min_count=2, max_translations=50)

    model = {
        'src_word2id': src_word2id,
        'src_id2word': src_id2word,
        'trg_word2id': trg_word2id,
        'trg_id2word': trg_id2word,
        'lex_probs': lex_probs,
        'lm': lm,
        'phrase_table': phrase_counts,
    }

    # optional cache (not relied upon for correctness)
    try:
        os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
        with open(MODEL_PATH, 'wb') as f:
            pickle.dump(model, f, protocol=pickle.HIGHEST_PROTOCOL)
    except Exception:
        pass

    return model


class Decoder:
    def __init__(self, model, lambda_tm=0.6, lambda_lm=0.4, lambda_wp=0.0,
                 beam_size=6, max_src_phrase_len=3, max_lex_trans=10):
        self.src_word2id = model['src_word2id']
        self.src_id2word = model['src_id2word']
        self.trg_word2id = model['trg_word2id']
        self.trg_id2word = model['trg_id2word']
        self.lex_probs = model['lex_probs']
        self.lm = model['lm']
        self.phrase_table = model['phrase_table']
        self.lambda_tm = lambda_tm
        self.lambda_lm = lambda_lm
        self.lambda_wp = lambda_wp
        self.beam_size = beam_size
        self.max_src_phrase_len = max_src_phrase_len
        self.max_lex_trans = max_lex_trans

        # Precompute sorted lexical options for efficiency
        self.lex_sorted = {}
        for f_id, probs in self.lex_probs.items():
            items = sorted(probs.items(), key=lambda x: x[1], reverse=True)
            self.lex_sorted[f_id] = items

    def decode_sentence(self, src_line: str) -> str:
        src_line = src_line.strip()
        if not src_line:
            return ''
        tokens = src_line.split()

        # map to known src ids; track unknown positions
        src_ids = []
        unk_positions = []
        for i, w in enumerate(tokens):
            sid = self.src_word2id.get(w)
            if sid is None:
                unk_positions.append(i)
            else:
                src_ids.append((i, sid))

        if not src_ids:
            # nothing known: just echo source (reasonable fallback for names etc.)
            return src_line

        seq_sids = [sid for (_, sid) in src_ids]
        J = len(seq_sids)
        max_len = self.max_src_phrase_len
        lm = self.lm
        phrase_table = self.phrase_table

        # hypothesis: (score, pos, lm_state(tuple), out_tokens[list of str])
        init_hist = (lm.bos,) * (MAX_NGRAM_ORDER - 1)
        beam = [(0.0, 0, init_hist, [])]

        while True:
            new_beam = []
            any_extended = False
            for score, pos, hist, out_tokens in beam:
                if pos >= J:
                    new_beam.append((score, pos, hist, out_tokens))
                    continue
                any_extended = True

                local_options = []
                for L in range(1, min(max_len, J - pos) + 1):
                    src_phrase = tuple(seq_sids[pos:pos + L])
                    # phrase table options
                    opts = phrase_table.get(src_phrase)
                    if opts:
                        for tgt_ids, log_p_tm in opts:
                            tgt_tokens = [self.trg_id2word[tid] for tid in tgt_ids]
                            local_options.append((L, tgt_tokens, log_p_tm))
                    # word-level lexical options for single-word phrases
                    if L == 1:
                        sid = src_phrase[0]
                        lex_items = self.lex_sorted.get(sid)
                        if lex_items:
                            for e_id, prob in lex_items[: self.max_lex_trans]:
                                tgt_tokens = [self.trg_id2word[e_id]]
                                log_p_tm = math.log(prob)
                                local_options.append((1, tgt_tokens, log_p_tm))

                if not local_options:
                    # fallback: copy single source word
                    L = 1
                    w_src = self.src_id2word[seq_sids[pos]]
                    tgt_tokens = [w_src]
                    log_p_tm = math.log(1e-4)
                    local_options.append((L, tgt_tokens, log_p_tm))

                for L, tgt_tokens, log_p_tm in local_options:
                    lm_logp, new_hist = lm.score_tokens(hist, tgt_tokens)
                    new_score = (score + self.lambda_tm * log_p_tm
                                 + self.lambda_lm * lm_logp
                                 + self.lambda_wp * len(tgt_tokens))
                    new_out = out_tokens + tgt_tokens
                    new_beam.append((new_score, pos + L, new_hist, new_out))

            if not any_extended:
                break

            new_beam.sort(key=lambda x: x[0], reverse=True)
            beam = new_beam[: self.beam_size]

            if all(pos >= J for (_, pos, _, _) in beam):
                break

        # finalize with EOS
        best_tokens = None
        best_score = -1e18
        for score, pos, hist, out_tokens in beam:
            if pos != J:
                continue
            eos_logp, _ = lm.score_eos(hist)
            final_score = score + self.lambda_lm * eos_logp
            if best_tokens is None or final_score > best_score:
                best_score = final_score
                best_tokens = out_tokens

        if best_tokens is None:
            best_tokens = beam[0][3]

        # Append unknown source tokens at end as a fallback.
        if unk_positions:
            unk_tokens = [tokens[i] for i in unk_positions]
            best_tokens = best_tokens + unk_tokens

        return ' '.join(best_tokens)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--test-dir', required=True)
    args = ap.parse_args()

    model = train_models()
    decoder = Decoder(model, lambda_tm=0.6, lambda_lm=0.4, lambda_wp=0.0,
                     beam_size=6, max_src_phrase_len=3, max_lex_trans=0)

    src_path = os.path.join(args.test_dir, 'source.de')
    out_path = os.path.join('/output', 'predictions.en')

    with open(src_path, 'r', encoding='utf-8') as fin, open(out_path, 'w', encoding='utf-8') as fout:
        for line in fin:
            line = line.rstrip('\n')
            if not line:
                fout.write('\n')
                continue
            translation = decoder.decode_sentence(line)
            if translation is None:
                translation = ''
            fout.write(translation + '\n')


if __name__ == '__main__':
    main()
