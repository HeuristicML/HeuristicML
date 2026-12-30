import os
import sys
import math
import time
from collections import Counter, defaultdict
from typing import Dict, List, Tuple, Optional, Iterable, Set

TRAIN_SRC = '/data/train/source.de'
TRAIN_TGT = '/data/train/reference.en'
OUTPUT_PATH = '/output/predictions.en'
TEST_DIR = os.environ.get('TEST_DIR', '/data/test')
TEST_SRC = os.path.join(TEST_DIR, 'source.de')

# ------------- parameters -------------

def env_int(name: str, default: int) -> int:
    v = os.environ.get(name)
    return int(v) if v not in (None, '') else default


def env_float(name: str, default: float) -> float:
    v = os.environ.get(name)
    return float(v) if v not in (None, '') else default


MAX_PHRASE_LEN = env_int('MAX_PHRASE_LEN', 6)
MAX_TGT_PHRASE_LEN = env_int('MAX_TGT_PHRASE_LEN', 8)
LM_ORDER = env_int('LM_ORDER', 4)
TOP_WORD_CANDS = env_int('TOP_WORD_CANDS', 16)
RAW_WORD_KEEP = env_int('RAW_WORD_KEEP', 72)
RAW_WORD_TRIM_AT = env_int('RAW_WORD_TRIM_AT', 160)
WORD_EM_ITERS = env_int('WORD_EM_ITERS', 2)
BEAM_SIZE = env_int('BEAM_SIZE', 80)
BEAM_DELTA = env_float('BEAM_DELTA', 12.0)
REORDER_WINDOW = env_int('REORDER_WINDOW', 0)
PHRASE_OPTION_LIMIT = env_int('PHRASE_OPTION_LIMIT', 12)
SPAN_OPTION_LIMIT = env_int('SPAN_OPTION_LIMIT', 8)
LONG_SENT_SPLIT = env_int('LONG_SENT_SPLIT', 48)
TRAIN_LIMIT = env_int('LIMIT_TRAIN', 0)
MAX_DECODE_SENTS = env_int('MAX_DECODE_SENTS', 0)

W_TM_DIR = env_float('W_TM_DIR', 1.15)
W_TM_INV = env_float('W_TM_INV', 0.25)
W_LM = env_float('W_LM', 0.80)
W_WORD_BONUS = env_float('W_WORD_BONUS', 0.16)
W_DIST = env_float('W_DIST', -0.23)
W_COPY_PEN = env_float('W_COPY_PEN', -0.55)
W_PHRASE_PEN = env_float('W_PHRASE_PEN', -0.01)
W_COUNT = env_float('W_COUNT', 0.08)

BACKOFF_ALPHA = env_float('BACKOFF_ALPHA', 0.4)
NULL_MASS = env_float('NULL_MASS', 0.03)
POS_ALPHA = env_float('POS_ALPHA', 4.0)
NULL_LOG_THRESHOLD = env_float('NULL_LOG_THRESHOLD', -6.8)

BOS = 0
EOS = 1
UNK = 2
NEG_INF = -1e30
LOG_BACKOFF_ALPHA = math.log(BACKOFF_ALPHA)

# ------------- helpers -------------

def log(msg: str) -> None:
    sys.stderr.write(msg + '\n')
    sys.stderr.flush()


def is_punct(tok: str) -> bool:
    if not tok:
        return False
    for ch in tok:
        if ch.isalnum():
            return False
    return True


def is_numberish(tok: str) -> bool:
    has_digit = any(ch.isdigit() for ch in tok)
    if not has_digit:
        return False
    return all(ch.isdigit() or ch in '.,:/-%+_' for ch in tok)


def normalize_for_cognate(tok: str) -> str:
    s = tok
    # keep html escapes untouched mostly; they already match across languages often
    replacements = [
        ('ä', 'a'), ('ö', 'o'), ('ü', 'u'), ('ß', 'ss'),
        ('ae', 'a'), ('oe', 'o'), ('ue', 'u'),
    ]
    for a, b in replacements:
        s = s.replace(a, b)
    return s


def diag_weight(i: int, I: int, j: int, J: int) -> float:
    fi = (i + 0.5) / I
    ej = (j + 0.5) / J
    return 1.0 / (1.0 + POS_ALPHA * abs(fi - ej))


def span_mask(i: int, j: int) -> int:
    return ((1 << (j - i + 1)) - 1) << i


def contiguous_uncovered(mask: int, i: int, j: int) -> bool:
    bits = span_mask(i, j)
    return (mask & bits) == 0


def first_uncovered(mask: int, n: int) -> int:
    i = 0
    while i < n and ((mask >> i) & 1):
        i += 1
    return i

# ------------- vocab and corpus -------------

class Vocab:
    def __init__(self, specials: Optional[List[str]] = None):
        self.word2id: Dict[str, int] = {}
        self.id2word: List[str] = []
        if specials:
            for w in specials:
                self.add(w)

    def add(self, word: str) -> int:
        idx = self.word2id.get(word)
        if idx is not None:
            return idx
        idx = len(self.id2word)
        self.word2id[word] = idx
        self.id2word.append(word)
        return idx

    def get(self, word: str) -> Optional[int]:
        return self.word2id.get(word)

    def __len__(self) -> int:
        return len(self.id2word)


class Corpus:
    def __init__(self):
        self.src_vocab = Vocab()
        self.tgt_vocab = Vocab(['<s>', '</s>', '<unk>'])
        self.train_src: List[List[int]] = []
        self.train_tgt: List[List[int]] = []
        self.src_tok_count: List[int] = []
        self.tgt_tok_count: List[int] = [0, 0, 0]
        self.src_sent_count: List[int] = []
        self.tgt_sent_count: List[int] = [0, 0, 0]
        self.exact_mem: Dict[str, str] = {}
        exact_counts: Dict[str, Counter] = defaultdict(Counter)
        self._exact_counts = exact_counts

    def _ensure_src(self, idx: int):
        if idx >= len(self.src_tok_count):
            pad = idx + 1 - len(self.src_tok_count)
            self.src_tok_count.extend([0] * pad)
            self.src_sent_count.extend([0] * pad)

    def _ensure_tgt(self, idx: int):
        if idx >= len(self.tgt_tok_count):
            pad = idx + 1 - len(self.tgt_tok_count)
            self.tgt_tok_count.extend([0] * pad)
            self.tgt_sent_count.extend([0] * pad)

    def load(self, src_path: str, tgt_path: str, limit: int = 0):
        start = time.time()
        with open(src_path, 'r', encoding='utf-8') as fs, open(tgt_path, 'r', encoding='utf-8') as ft:
            for idx, (ls, lt) in enumerate(zip(fs, ft), start=1):
                if limit and idx > limit:
                    break
                s_tok = ls.rstrip('\n').split()
                t_tok = lt.rstrip('\n').split()
                s_ids = []
                t_ids = []
                s_set = set()
                t_set = set()
                for tok in s_tok:
                    sid = self.src_vocab.add(tok)
                    self._ensure_src(sid)
                    self.src_tok_count[sid] += 1
                    s_ids.append(sid)
                    s_set.add(sid)
                for sid in s_set:
                    self.src_sent_count[sid] += 1
                for tok in t_tok:
                    tid = self.tgt_vocab.add(tok)
                    self._ensure_tgt(tid)
                    self.tgt_tok_count[tid] += 1
                    t_ids.append(tid)
                    t_set.add(tid)
                for tid in t_set:
                    self.tgt_sent_count[tid] += 1
                self.train_src.append(s_ids)
                self.train_tgt.append(t_ids)
                self._exact_counts[' '.join(s_tok)][' '.join(t_tok)] += 1
                if idx % 20000 == 0:
                    log(f'loaded {idx} sentence pairs in {time.time() - start:.1f}s')
        self.exact_mem = {s: c.most_common(1)[0][0] for s, c in self._exact_counts.items()}
        self._exact_counts = {}
        log(f'loaded corpus lines={len(self.train_src)} src_vocab={len(self.src_vocab)} tgt_vocab={len(self.tgt_vocab)}')

# ------------- language model -------------

class NGramLM:
    def __init__(self, order: int):
        self.order = order
        self.counts: List[Dict[Tuple[int, ...], int]] = [None] + [defaultdict(int) for _ in range(order)]
        self.total_unigrams = 0
        self.unk_logprob = -12.0
        self.cache: Dict[Tuple[Tuple[int, ...], int], Tuple[float, Tuple[int, ...]]] = {}

    def train(self, sentences: List[List[int]]):
        start = time.time()
        for idx, sent in enumerate(sentences, start=1):
            toks = [BOS] + sent + [EOS]
            n_toks = len(toks)
            for n in range(1, self.order + 1):
                d = self.counts[n]
                lim = n_toks - n + 1
                for i in range(lim):
                    d[tuple(toks[i:i+n])] += 1
            if idx % 20000 == 0:
                log(f'lm counted {idx} sentences in {time.time() - start:.1f}s')
        self.total_unigrams = sum(self.counts[1].values())
        self.unk_logprob = math.log(1.0 / max(10, self.total_unigrams)) - 4.0
        log('lm sizes ' + ' '.join(f'{n}:{len(self.counts[n])}' for n in range(1, self.order + 1)))

    def score_word(self, context: Tuple[int, ...], word: int) -> Tuple[float, Tuple[int, ...]]:
        key = (context, word)
        got = self.cache.get(key)
        if got is not None:
            return got
        score = 0.0
        max_n = min(self.order, len(context) + 1)
        found = False
        for n in range(max_n, 0, -1):
            prefix = context[-(n-1):] if n > 1 else ()
            gram = prefix + (word,)
            c = self.counts[n].get(gram, 0)
            if c:
                if n == 1:
                    score += math.log(c / self.total_unigrams)
                else:
                    denom = self.counts[n-1].get(prefix, 1)
                    score += math.log(c / denom)
                found = True
                break
            if n > 1:
                score += LOG_BACKOFF_ALPHA
        if not found:
            score += self.unk_logprob
        new_context = (context + (word,))[-(self.order - 1):] if self.order > 1 else ()
        out = (score, new_context)
        self.cache[key] = out
        return out

    def score_tokens(self, context: Tuple[int, ...], words: List[int]) -> Tuple[float, Tuple[int, ...]]:
        s = 0.0
        ctx = context
        for w in words:
            z, ctx = self.score_word(ctx, w)
            s += z
        return s, ctx

# ------------- lexical candidates and EM -------------

def build_word_candidates(corpus: Corpus) -> Tuple[List[List[int]], List[List[float]], List[List[int]], List[List[float]]]:
    start = time.time()
    pair_counts: Dict[int, Counter] = defaultdict(Counter)
    src_df = corpus.src_sent_count
    tgt_df = corpus.tgt_sent_count
    for idx, (src, tgt) in enumerate(zip(corpus.train_src, corpus.train_tgt), start=1):
        s_set = set(src)
        t_set = set(tgt)
        for f in s_set:
            c = pair_counts[f]
            for e in t_set:
                c[e] += 1
            if len(c) > RAW_WORD_TRIM_AT:
                pair_counts[f] = Counter(dict(c.most_common(RAW_WORD_KEEP)))
        if idx % 20000 == 0:
            log(f'lex cooc {idx} lines in {time.time() - start:.1f}s')

    cand_ids: List[List[int]] = [[] for _ in range(len(corpus.src_vocab))]
    init_probs: List[List[float]] = [[] for _ in range(len(corpus.src_vocab))]
    rev_tmp: Dict[int, Counter] = defaultdict(Counter)

    for f in range(len(corpus.src_vocab)):
        cnt = pair_counts.get(f)
        if not cnt:
            continue
        src_tok = corpus.src_vocab.id2word[f]
        scored = []
        for e, v in cnt.items():
            tgt_tok = corpus.tgt_vocab.id2word[e]
            s = v / math.sqrt(max(1, src_df[f]) * max(1, tgt_df[e]))
            if src_tok == tgt_tok:
                s *= 2.5
            if is_punct(src_tok) and src_tok == tgt_tok:
                s *= 5.0
            if is_numberish(src_tok) and src_tok == tgt_tok:
                s *= 5.0
            if normalize_for_cognate(src_tok) == normalize_for_cognate(tgt_tok):
                s *= 1.2
            scored.append((s, e, v))
        scored.sort(reverse=True)
        chosen = scored[:TOP_WORD_CANDS]
        if not chosen:
            continue
        ids = []
        ps = []
        total = 0.0
        for s, e, raw in chosen:
            s = max(s, 1e-9)
            ids.append(e)
            ps.append(s)
            total += s
            rev_tmp[e][f] += raw
        eid = corpus.tgt_vocab.get(src_tok)
        if eid is not None and eid not in ids:
            ids.append(eid)
            ps.append(0.02)
            total += 0.02
            rev_tmp[eid][f] += 1
        if total <= 0.0:
            continue
        ps = [p / total for p in ps]
        cand_ids[f] = ids
        init_probs[f] = ps

    rev_ids: List[List[int]] = [[] for _ in range(len(corpus.tgt_vocab))]
    rev_probs: List[List[float]] = [[] for _ in range(len(corpus.tgt_vocab))]
    for e in range(len(corpus.tgt_vocab)):
        cnt = rev_tmp.get(e)
        if not cnt:
            continue
        tgt_tok = corpus.tgt_vocab.id2word[e]
        scored = []
        for f, v in cnt.items():
            src_tok = corpus.src_vocab.id2word[f]
            s = v / math.sqrt(max(1, tgt_df[e]) * max(1, src_df[f]))
            if src_tok == tgt_tok:
                s *= 2.5
            if is_punct(tgt_tok) and src_tok == tgt_tok:
                s *= 5.0
            if is_numberish(tgt_tok) and src_tok == tgt_tok:
                s *= 5.0
            if normalize_for_cognate(src_tok) == normalize_for_cognate(tgt_tok):
                s *= 1.2
            scored.append((s, f))
        scored.sort(reverse=True)
        chosen = scored[:TOP_WORD_CANDS]
        if not chosen:
            continue
        ids = []
        ps = []
        total = 0.0
        for s, f in chosen:
            s = max(s, 1e-9)
            ids.append(f)
            ps.append(s)
            total += s
        fid = corpus.src_vocab.get(tgt_tok)
        if fid is not None and fid not in ids:
            ids.append(fid)
            ps.append(0.02)
            total += 0.02
        ps = [p / total for p in ps]
        rev_ids[e] = ids
        rev_probs[e] = ps

    log(f'word candidates ready in {time.time() - start:.1f}s')
    return cand_ids, init_probs, rev_ids, rev_probs


def em_refine(src_sents: List[List[int]], tgt_sents: List[List[int]], cand_ids: List[List[int]], init_probs: List[List[float]], iters: int) -> List[List[float]]:
    probs = [list(x) for x in init_probs]
    if iters <= 0:
        return probs
    overall = time.time()
    for it in range(iters):
        start = time.time()
        num = [([0.0] * len(c)) if c else [] for c in cand_ids]
        den = [0.0] * len(cand_ids)
        for idx, (src, tgt) in enumerate(zip(src_sents, tgt_sents), start=1):
            tgt_pos: Dict[int, List[int]] = defaultdict(list)
            for j, e in enumerate(tgt):
                tgt_pos[e].append(j)
            I = len(src)
            J = len(tgt)
            for i, f in enumerate(src):
                ids = cand_ids[f]
                if not ids:
                    continue
                ps = probs[f]
                vals = []
                z = NULL_MASS
                for k, e in enumerate(ids):
                    poslist = tgt_pos.get(e)
                    if not poslist:
                        continue
                    subtotal = 0.0
                    for j in poslist:
                        subtotal += diag_weight(i, I, j, J)
                    if subtotal <= 0.0:
                        continue
                    v = ps[k] * subtotal
                    vals.append((k, v))
                    z += v
                if z <= 0.0:
                    continue
                invz = 1.0 / z
                for k, v in vals:
                    c = v * invz
                    num[f][k] += c
                    den[f] += c
            if idx % 20000 == 0:
                log(f'em iter {it+1}/{iters}: {idx} lines in {time.time() - start:.1f}s')
        for f, ids in enumerate(cand_ids):
            if not ids:
                continue
            total = den[f]
            prior = init_probs[f]
            if total <= 0.0:
                probs[f] = list(prior)
            else:
                z = total + BACKOFF_ALPHA
                probs[f] = [(num[f][k] + BACKOFF_ALPHA * prior[k]) / z for k in range(len(ids))]
        log(f'em iter {it+1}/{iters} done in {time.time() - start:.1f}s')
    log(f'em total {time.time() - overall:.1f}s')
    return probs

# ------------- word alignments -------------

def viterbi_forward(src: List[int], tgt: List[int], cand_ids: List[List[int]], probs: List[List[float]]) -> List[int]:
    tgt_pos: Dict[int, List[int]] = defaultdict(list)
    for j, e in enumerate(tgt):
        tgt_pos[e].append(j)
    I = len(src)
    J = len(tgt)
    null_log = math.log(NULL_MASS)
    out = [-1] * I
    for i, f in enumerate(src):
        ids = cand_ids[f] if f < len(cand_ids) else []
        if not ids:
            continue
        ps = probs[f]
        best_j = -1
        best_s = null_log
        for k, e in enumerate(ids):
            poslist = tgt_pos.get(e)
            if not poslist:
                continue
            p = ps[k]
            if p <= 0.0:
                continue
            lp = math.log(p)
            for j in poslist:
                s = lp + math.log(diag_weight(i, I, j, J))
                if s > best_s:
                    best_s = s
                    best_j = j
        if best_s > NULL_LOG_THRESHOLD:
            out[i] = best_j
    return out


def symmetrize_grow_diag_final(direct: List[int], reverse: List[int], src_len: int, tgt_len: int) -> Set[Tuple[int, int]]:
    a_d = {(i, j) for i, j in enumerate(direct) if j >= 0}
    a_r = {(i, j) for j, i in enumerate(reverse) if i >= 0}
    inter = set(a_d & a_r)
    union = set(a_d | a_r)
    aligned_src = {i for i, _ in inter}
    aligned_tgt = {j for _, j in inter}
    neigh = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
    changed = True
    while changed:
        changed = False
        current = list(inter)
        for i, j in current:
            for di, dj in neigh:
                ii = i + di
                jj = j + dj
                if not (0 <= ii < src_len and 0 <= jj < tgt_len):
                    continue
                if (ii, jj) not in union:
                    continue
                if ii not in aligned_src or jj not in aligned_tgt:
                    inter.add((ii, jj))
                    aligned_src.add(ii)
                    aligned_tgt.add(jj)
                    changed = True
    for i, j in union:
        if i not in aligned_src or j not in aligned_tgt:
            inter.add((i, j))
            aligned_src.add(i)
            aligned_tgt.add(j)
    return inter

# ------------- phrase extraction -------------

def prepare_test_phrases(test_lines: List[str], src_vocab: Vocab) -> Tuple[List[List[str]], List[List[Optional[int]]], Set[Tuple[int, ...]]]:
    str_sents: List[List[str]] = []
    id_sents: List[List[Optional[int]]] = []
    needed: Set[Tuple[int, ...]] = set()
    for line in test_lines:
        toks = line.split()
        ids = [src_vocab.get(tok) for tok in toks]
        str_sents.append(toks)
        id_sents.append(ids)
        n = len(ids)
        for i in range(n):
            phrase: List[int] = []
            for j in range(i, min(n, i + MAX_PHRASE_LEN)):
                sid = ids[j]
                if sid is None:
                    break
                phrase.append(sid)
                needed.add(tuple(phrase))
    return str_sents, id_sents, needed


def extract_phrases_for_sentence(src: List[int], tgt: List[int], alignment: Set[Tuple[int, int]], needed: Set[Tuple[int, ...]],
                                 phrase_counts: Dict[Tuple[int, ...], Counter], src_totals: Counter, tgt_totals: Counter):
    I = len(src)
    J = len(tgt)
    src2t = [[] for _ in range(I)]
    tgt2s = [[] for _ in range(J)]
    for i, j in alignment:
        src2t[i].append(j)
        tgt2s[j].append(i)

    for i1 in range(I):
        cur_src: List[int] = []
        for i2 in range(i1, min(I, i1 + MAX_PHRASE_LEN)):
            cur_src.append(src[i2])
            src_phrase = tuple(cur_src)
            if src_phrase not in needed:
                continue
            aligned = []
            for i in range(i1, i2 + 1):
                aligned.extend(src2t[i])
            if not aligned:
                continue
            j1 = min(aligned)
            j2 = max(aligned)
            if j2 - j1 + 1 > MAX_TGT_PHRASE_LEN:
                continue
            ok = True
            for j in range(j1, j2 + 1):
                for i in tgt2s[j]:
                    if i < i1 or i > i2:
                        ok = False
                        break
                if not ok:
                    break
            if not ok:
                continue

            left = j1
            while left > 0 and not tgt2s[left - 1]:
                left -= 1
            right = j2
            while right + 1 < J and not tgt2s[right + 1]:
                right += 1

            l = j1
            while True:
                r = j2
                while True:
                    if r - l + 1 <= MAX_TGT_PHRASE_LEN:
                        tgt_phrase = tuple(tgt[l:r + 1])
                        cnt = phrase_counts[src_phrase]
                        cnt[tgt_phrase] += 1
                        if len(cnt) > 80:
                            phrase_counts[src_phrase] = Counter(dict(cnt.most_common(50)))
                            cnt = phrase_counts[src_phrase]
                        src_totals[src_phrase] += 1
                        tgt_totals[tgt_phrase] += 1
                    r += 1
                    if r > right or tgt2s[r]:
                        break
                l -= 1
                if l < left or tgt2s[l]:
                    break


def build_phrase_table(corpus: Corpus, needed: Set[Tuple[int, ...]], direct_ids: List[List[int]], direct_probs: List[List[float]],
                       reverse_ids: List[List[int]], reverse_probs: List[List[float]]) -> Dict[Tuple[int, ...], List[Tuple[Tuple[int, ...], float, float, int]]]:
    start = time.time()
    phrase_counts: Dict[Tuple[int, ...], Counter] = defaultdict(Counter)
    src_totals: Counter = Counter()
    tgt_totals: Counter = Counter()
    for idx, (src, tgt) in enumerate(zip(corpus.train_src, corpus.train_tgt), start=1):
        d = viterbi_forward(src, tgt, direct_ids, direct_probs)
        r = viterbi_forward(tgt, src, reverse_ids, reverse_probs)
        ali = symmetrize_grow_diag_final(d, r, len(src), len(tgt))
        extract_phrases_for_sentence(src, tgt, ali, needed, phrase_counts, src_totals, tgt_totals)
        if idx % 10000 == 0:
            log(f'phrase extraction {idx} lines in {time.time() - start:.1f}s ; source phrases {len(phrase_counts)}')
    table: Dict[Tuple[int, ...], List[Tuple[Tuple[int, ...], float, float, int]]] = {}
    for src_phrase, cnt in phrase_counts.items():
        total_src = max(1, src_totals[src_phrase])
        items = []
        for tgt_phrase, c in cnt.items():
            p_dir = c / total_src
            p_inv = c / max(1, tgt_totals[tgt_phrase])
            items.append((tgt_phrase, math.log(p_dir), math.log(p_inv), c))
        items.sort(key=lambda x: (x[3], x[1] + 0.2 * x[2]), reverse=True)
        table[src_phrase] = items[:PHRASE_OPTION_LIMIT]
    log(f'phrase table built in {time.time() - start:.1f}s with {len(table)} source phrases')
    return table

# ------------- fallback lexical translation -------------

def build_word_best(cand_ids: List[List[int]], probs: List[List[float]]) -> Dict[int, List[int]]:
    best = {}
    for f, ids in enumerate(cand_ids):
        if not ids:
            continue
        pairs = sorted(zip(probs[f], ids), reverse=True)
        best[f] = [e for _, e in pairs[:4]]
    return best


def cognate_target(tok: str, corpus: Corpus) -> Optional[str]:
    norm = normalize_for_cognate(tok)
    if len(norm) < 5:
        return None
    candidates = [
        tok,
        norm,
        norm.replace('isch', 'ic'),
        norm.replace('ismus', 'ism'),
        norm.replace('tion', 'tion'),
        norm.replace('itaet', 'ity').replace('ität', 'ity'),
        norm.replace('iv', 'ive'),
        norm.replace('ell', 'al'),
    ]
    suffixes = ['en', 'er', 'e', 'n', 's', 'em', 'es', 'ung', 'ungen', 'lich', 'keit', 'heiten']
    for suf in suffixes:
        if norm.endswith(suf) and len(norm) - len(suf) >= 4:
            stem = norm[:-len(suf)]
            candidates.extend([stem, stem + 'e', stem + 'ion', stem + 'ic', stem + 'al', stem + 'ity'])
    best = None
    best_score = 0.0
    for cand in candidates:
        eid = corpus.tgt_vocab.get(cand)
        if eid is None:
            continue
        sc = 1.0 + math.log(1 + corpus.tgt_tok_count[eid])
        if sc > best_score:
            best_score = sc
            best = cand
    return best


def fallback_word_options(src_tok: str, src_id: Optional[int], corpus: Corpus, word_best: Dict[int, List[int]]) -> List[List[str]]:
    opts: List[List[str]] = []
    if src_id is not None and src_id in word_best:
        for eid in word_best[src_id][:3]:
            opts.append([corpus.tgt_vocab.id2word[eid]])
    if is_punct(src_tok) or is_numberish(src_tok):
        if [src_tok] not in opts:
            opts.insert(0, [src_tok])
        seen = set()
        uniq = []
        for o in opts:
            t = tuple(o)
            if t not in seen:
                seen.add(t)
                uniq.append(o)
        return uniq[:4]
    if '-' in src_tok and len(src_tok) > 2:
        parts = [p for p in src_tok.split('-') if p]
        if len(parts) >= 2:
            joined = []
            for p in parts:
                pid = corpus.src_vocab.get(p)
                if pid is not None and pid in word_best:
                    joined.append(corpus.tgt_vocab.id2word[word_best[pid][0]])
                else:
                    cg = cognate_target(p, corpus)
                    joined.append(cg if cg else p)
            opts.append(['-'.join(joined)])
            opts.append(joined)
    cg = cognate_target(src_tok, corpus)
    if cg is not None:
        opts.append([cg])
    if [src_tok] not in opts:
        opts.append([src_tok])
    seen = set()
    uniq = []
    for o in opts:
        t = tuple(o)
        if t not in seen:
            seen.add(t)
            uniq.append(o)
    return uniq[:4]

# ------------- decoder -------------

class TranslationOption:
    __slots__ = ('start', 'end', 'out_str', 'out_ids', 'tm_dir', 'tm_inv', 'count', 'copy_pen', 'base_score')
    def __init__(self, start: int, end: int, out_str: List[str], out_ids: List[int], tm_dir: float, tm_inv: float, count: int, copy_pen: float):
        self.start = start
        self.end = end
        self.out_str = out_str
        self.out_ids = out_ids
        self.tm_dir = tm_dir
        self.tm_inv = tm_inv
        self.count = count
        self.copy_pen = copy_pen
        self.base_score = (
            W_TM_DIR * tm_dir +
            W_TM_INV * tm_inv +
            W_COUNT * math.log(1 + count) +
            W_WORD_BONUS * len(out_str) +
            W_PHRASE_PEN
        )
        if copy_pen:
            self.base_score += W_COPY_PEN * copy_pen


class Hyp:
    __slots__ = ('score', 'coverage', 'last_end', 'ctx', 'words', 'prev', 'opt')
    def __init__(self, score: float, coverage: int, last_end: int, ctx: Tuple[int, ...], words: int, prev=None, opt=None):
        self.score = score
        self.coverage = coverage
        self.last_end = last_end
        self.ctx = ctx
        self.words = words
        self.prev = prev
        self.opt = opt


def option_ids_from_str(toks: List[str], tgt_vocab: Vocab) -> List[int]:
    out = []
    for tok in toks:
        tid = tgt_vocab.get(tok)
        if tid is None:
            tid = UNK
        out.append(tid)
    return out


def precompute_options(src_toks: List[str], src_ids: List[Optional[int]], corpus: Corpus,
                       phrase_table: Dict[Tuple[int, ...], List[Tuple[Tuple[int, ...], float, float, int]]],
                       word_best: Dict[int, List[int]]) -> Dict[Tuple[int, int], List[TranslationOption]]:
    n = len(src_toks)
    opts: Dict[Tuple[int, int], List[TranslationOption]] = {}
    for i in range(n):
        phrase_ids: List[int] = []
        for j in range(i, min(n, i + MAX_PHRASE_LEN)):
            sid = src_ids[j]
            if sid is None:
                break
            phrase_ids.append(sid)
            entries = phrase_table.get(tuple(phrase_ids))
            if not entries:
                continue
            cur = []
            for tgt_phrase, pdir, pinv, cnt in entries[:SPAN_OPTION_LIMIT]:
                out_ids = list(tgt_phrase)
                out_str = [corpus.tgt_vocab.id2word[t] for t in out_ids]
                cur.append(TranslationOption(i, j, out_str, out_ids, pdir, pinv, cnt, 0.0))
            opts[(i, j)] = cur
        # single word fallbacks
        key = (i, i)
        cur = opts.get(key, [])
        existing = {tuple(o.out_str) for o in cur}
        for out_str in fallback_word_options(src_toks[i], src_ids[i], corpus, word_best):
            if tuple(out_str) in existing:
                continue
            out_ids = option_ids_from_str(out_str, corpus.tgt_vocab)
            copy_pen = 1.0 if len(out_str) == 1 and out_str[0] == src_toks[i] and not (is_punct(src_toks[i]) or is_numberish(src_toks[i])) else 0.0
            cur.append(TranslationOption(i, i, out_str, out_ids, math.log(2e-4), math.log(2e-4), 1, copy_pen))
            if len(cur) >= SPAN_OPTION_LIMIT:
                break
        if cur:
            opts[key] = cur
    return opts


def prune_hyps(hyps: List[Hyp]) -> List[Hyp]:
    if not hyps:
        return hyps
    hyps.sort(key=lambda h: h.score, reverse=True)
    best = hyps[0].score
    cutoff = best - BEAM_DELTA
    pruned = [h for h in hyps if h.score >= cutoff]
    if len(pruned) > BEAM_SIZE:
        pruned = pruned[:BEAM_SIZE]
    return pruned


def decode_sentence_tokens(src_toks: List[str], src_ids: List[Optional[int]], corpus: Corpus,
                           phrase_table: Dict[Tuple[int, ...], List[Tuple[Tuple[int, ...], float, float, int]]],
                           word_best: Dict[int, List[int]], lm: NGramLM) -> List[str]:
    n = len(src_toks)
    if n == 0:
        return ['.']
    options = precompute_options(src_toks, src_ids, corpus, phrase_table, word_best)
    if not options:
        return [tok for tok in src_toks] if src_toks else ['.']

    stacks: List[List[Hyp]] = [[] for _ in range(n + 1)]
    stacks[0] = [Hyp(0.0, 0, -1, (BOS,), 0, None, None)]

    for covered in range(n):
        if not stacks[covered]:
            continue
        stacks[covered] = prune_hyps(stacks[covered])
        next_buckets: Dict[int, Dict[Tuple[int, int, Tuple[int, ...]], Hyp]] = defaultdict(dict)
        for hyp in stacks[covered]:
            anchor = first_uncovered(hyp.coverage, n)
            if anchor >= n:
                continue
            max_start = min(n - 1, anchor + REORDER_WINDOW)
            for start in range(anchor, max_start + 1):
                if (hyp.coverage >> start) & 1:
                    continue
                for end in range(start, min(n - 1, start + MAX_PHRASE_LEN - 1) + 1):
                    if not contiguous_uncovered(hyp.coverage, start, end):
                        break
                    cand_list = options.get((start, end))
                    if not cand_list:
                        continue
                    dist = abs(start - (hyp.last_end + 1)) if hyp.last_end >= 0 else start
                    dist_score = W_DIST * dist
                    new_cov = hyp.coverage | span_mask(start, end)
                    new_cov_words = covered + (end - start + 1)
                    bucket = next_buckets[new_cov_words]
                    for opt in cand_list:
                        lm_score, new_ctx = lm.score_tokens(hyp.ctx, opt.out_ids)
                        score = hyp.score + opt.base_score + W_LM * lm_score + dist_score
                        key = (new_cov, end, new_ctx)
                        prev_best = bucket.get(key)
                        if prev_best is None or score > prev_best.score:
                            bucket[key] = Hyp(score, new_cov, end, new_ctx, hyp.words + len(opt.out_ids), hyp, opt)
        for cov_words, bucket in next_buckets.items():
            stacks[cov_words].extend(bucket.values())

    finals = []
    for hyp in prune_hyps(stacks[n]):
        eos_score, _ = lm.score_word(hyp.ctx, EOS)
        finals.append(Hyp(hyp.score + W_LM * eos_score, hyp.coverage, hyp.last_end, hyp.ctx, hyp.words, hyp.prev, hyp.opt))
    if not finals:
        # monotone fallback word-by-word
        out = []
        for tok, sid in zip(src_toks, src_ids):
            opts = fallback_word_options(tok, sid, corpus, word_best)
            out.extend(opts[0])
        return out if out else ['.']

    best = max(finals, key=lambda h: h.score)
    seq = []
    cur = best
    while cur is not None and cur.opt is not None:
        seq.append(cur.opt)
        cur = cur.prev
    seq.reverse()
    out = []
    for opt in seq:
        out.extend(opt.out_str)
    return out if out else ['.']


def split_point(src_toks: List[str]) -> Optional[int]:
    n = len(src_toks)
    if n <= LONG_SENT_SPLIT:
        return None
    mids = list(range(n // 2, -1, -1)) + list(range(n // 2 + 1, n))
    puncts = {'.', ',', ';', ':', '?', '!'}
    for i in mids:
        if src_toks[i] in puncts and 6 <= i <= n - 7:
            return i + 1
    for i in mids:
        if 8 <= i <= n - 8:
            return i
    return None


def decode_sentence(src_toks: List[str], src_ids: List[Optional[int]], corpus: Corpus,
                    phrase_table: Dict[Tuple[int, ...], List[Tuple[Tuple[int, ...], float, float, int]]],
                    word_best: Dict[int, List[int]], lm: NGramLM) -> List[str]:
    line = ' '.join(src_toks)
    mem = corpus.exact_mem.get(line)
    if mem is not None:
        return mem.split()
    sp = split_point(src_toks)
    if sp is None:
        return decode_sentence_tokens(src_toks, src_ids, corpus, phrase_table, word_best, lm)
    left = decode_sentence(src_toks[:sp], src_ids[:sp], corpus, phrase_table, word_best, lm)
    right = decode_sentence(src_toks[sp:], src_ids[sp:], corpus, phrase_table, word_best, lm)
    return left + right

# ------------- main -------------

def main():
    start_all = time.time()
    test_lines = [line.rstrip('\n') for line in open(TEST_SRC, 'r', encoding='utf-8')]
    if MAX_DECODE_SENTS:
        test_lines = test_lines[:MAX_DECODE_SENTS]
    log(f'test lines: {len(test_lines)} from {TEST_SRC}')

    corpus = Corpus()
    corpus.load(TRAIN_SRC, TRAIN_TGT, TRAIN_LIMIT)

    str_sents, id_sents, needed = prepare_test_phrases(test_lines, corpus.src_vocab)
    log(f'needed source phrases from test: {len(needed)}')

    lm = NGramLM(LM_ORDER)
    lm.train(corpus.train_tgt)

    cand_ids, init_probs, rev_ids, rev_init = build_word_candidates(corpus)
    direct_probs = em_refine(corpus.train_src, corpus.train_tgt, cand_ids, init_probs, WORD_EM_ITERS)
    reverse_probs = em_refine(corpus.train_tgt, corpus.train_src, rev_ids, rev_init, WORD_EM_ITERS)

    phrase_table = build_phrase_table(corpus, needed, cand_ids, direct_probs, rev_ids, reverse_probs)
    word_best = build_word_best(cand_ids, direct_probs)

    with open(OUTPUT_PATH, 'w', encoding='utf-8', newline='\n') as out:
        for idx, (src_toks, src_ids) in enumerate(zip(str_sents, id_sents), start=1):
            pred_toks = decode_sentence(src_toks, src_ids, corpus, phrase_table, word_best, lm)
            if not pred_toks:
                pred_toks = ['.']
            out.write(' '.join(pred_toks) + '\n')
            if idx % 200 == 0:
                log(f'decoded {idx}/{len(str_sents)} in {time.time() - start_all:.1f}s')
    log(f'finished all in {time.time() - start_all:.1f}s ; wrote {OUTPUT_PATH}')


if __name__ == '__main__':
    main()
