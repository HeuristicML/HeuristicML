#!/usr/bin/env python3
import argparse
import collections
import math
import sys


def is_alpha_word(w):
    return len(w) >= 3 and w.isalpha()


def learn_splitter(train_de_path, min_part_len=4, min_part_freq=10, min_word_len=8,
                   max_parts=4, split_ratio=1.0, use_bridges=True):
    freq = collections.Counter()
    with open(train_de_path, "r", encoding="utf-8") as f:
        for line in f:
            for w in line.split():
                freq[w] += 1

    # Valid standalone component words
    valid_parts = {w for w, c in freq.items() if c >= min_part_freq and len(w) >= min_part_len and w.isalpha()}
    # Also build fast prefix/suffix sets? Direct substring check on len 8..40 is super fast.

    # Data-driven discovery of 1-char and 2-char linking bridges from corpus statistics
    bridges = {""}
    if use_bridges:
        char_cnt = collections.Counter()
        bi_cnt = collections.Counter()
        tot_chars = 0
        for w, c in freq.items():
            if w.isalpha() and len(w) >= 4:
                tot_chars += len(w) * c
                for ch in w:
                    char_cnt[ch] += c
                for i in range(len(w) - 1):
                    bi_cnt[w[i:i + 2]] += c
        tot_bi = max(1, sum(bi_cnt.values()))

        b1_cnt = collections.Counter()
        b2_cnt = collections.Counter()
        n_cand = 0
        for w, c in freq.items():
            if not w.isalpha() or len(w) < min_word_len or c > 5:
                continue
            # Only look at words without an exact 2-split
            has_exact = False
            for i in range(min_part_len, len(w) - min_part_len + 1):
                if w[:i] in valid_parts and w[i:] in valid_parts:
                    has_exact = True
                    break
            if has_exact:
                continue
            n_cand += 1
            for i in range(min_part_len, len(w) - min_part_len):
                if w[:i] in valid_parts:
                    if w[i + 1:] in valid_parts:
                        b1_cnt[w[i]] += 1
                    if i + 2 <= len(w) - min_part_len and w[i + 2:] in valid_parts:
                        b2_cnt[w[i:i + 2]] += 1

        tot_b1 = max(1, sum(b1_cnt.values()))
        tot_b2 = max(1, sum(b2_cnt.values()))
        # Select 1-char bridges significantly enriched over background char rate
        for b, cnt in b1_cnt.most_common(5):
            if cnt < 50:
                continue
            bg = char_cnt[b] / max(1, tot_chars)
            obs = cnt / tot_b1
            if bg > 0 and (obs / bg) >= 2.0 and obs >= 0.15:
                bridges.add(b)
        for b, cnt in b2_cnt.most_common(5):
            if cnt < 50:
                continue
            bg = bi_cnt[b] / tot_bi
            obs = cnt / tot_b2
            if bg > 0 and (obs / bg) >= 3.0 and obs >= 0.15:
                bridges.add(b)

    # Sort bridges by length ascending (prefer exact "" over 1-char over 2-char on ties)
    bridge_list = sorted(bridges, key=lambda x: (len(x), x))
    return freq, valid_parts, bridge_list, min_part_len, min_part_freq, min_word_len, max_parts, split_ratio


def split_word(w, model, cache):
    if w in cache:
        return cache[w]
    freq, valid_parts, bridge_list, min_part_len, min_part_freq, min_word_len, max_parts, split_ratio = model
    if len(w) < min_word_len or not w.isalpha():
        res = (w,)
        cache[w] = res
        return res

    # DP: best[pos] = list indexed by k parts (1..max_parts) -> (sum_log_freq, prev_pos, part_str)
    L = len(w)
    NEG_INF = -1e18
    # dp_score[pos][k] = best sum of log(freq) using k parts covering w[:pos]
    dp_sc = [[NEG_INF] * (max_parts + 1) for _ in range(L + 1)]
    dp_prev = [[None] * (max_parts + 1) for _ in range(L + 1)]
    dp_sc[0][0] = 0.0

    # To prevent splitting into parts that overlap via weird bridges, allow bridges ONLY between parts (pos < L)
    for pos in range(L):
        for k in range(max_parts):
            base = dp_sc[pos][k]
            if base <= NEG_INF / 2:
                continue
            # Try segment w[pos:end]
            for end in range(pos + min_part_len, L + 1):
                part = w[pos:end]
                if part in valid_parts:
                    sc = base + math.log(freq[part])
                    if end == L:
                        if sc > dp_sc[L][k + 1]:
                            dp_sc[L][k + 1] = sc
                            dp_prev[L][k + 1] = (pos, part)
                    else:
                        # Advance past optional bridge (0, 1, or 2 chars)
                        # Wait: only apply bridge penalty=-0.15 so exact split wins ties
                        for b in bridge_list:
                            bl = len(b)
                            if end + bl <= L - min_part_len and w[end:end + bl] == b:
                                pen = 0.0 if bl == 0 else (-0.15 * bl)
                                if sc + pen > dp_sc[end + bl][k + 1]:
                                    dp_sc[end + bl][k + 1] = sc + pen
                                    dp_prev[end + bl][k + 1] = (pos, part)

    whole_f = freq.get(w, 0)
    # Require geometric mean > split_ratio * whole_f (and if whole_f == 0, split whenever valid!)
    best_geom = math.log(max(whole_f, 0.0) * split_ratio) if whole_f > 0 else -1e9
    best_k = 1
    for k in range(2, max_parts + 1):
        if dp_sc[L][k] > NEG_INF / 2:
            geom = dp_sc[L][k] / k
            if geom > best_geom:
                best_geom = geom
                best_k = k

    if best_k == 1:
        res = (w,)
    else:
        parts = []
        cur = L
        ck = best_k
        while ck > 0:
            ppos, pstr = dp_prev[cur][ck]
            parts.append(pstr)
            cur = ppos
            ck -= 1
        parts.reverse()
        res = tuple(parts)
    cache[w] = res
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_de", required=True)
    ap.add_argument("--in_files", nargs="+", required=True)
    ap.add_argument("--out_files", nargs="+", required=True)
    ap.add_argument("--min_part_len", type=int, default=4)
    ap.add_argument("--min_part_freq", type=int, default=10)
    ap.add_argument("--min_word_len", type=int, default=8)
    ap.add_argument("--max_parts", type=int, default=4)
    ap.add_argument("--split_ratio", type=float, default=1.0)
    ap.add_argument("--use_bridges", type=int, default=1)
    ap.add_argument("--mark_parts", type=int, default=0)  # 0=plain words, 1=append @@ on non-final parts
    args = ap.parse_args()
    assert len(args.in_files) == len(args.out_files)

    model = learn_splitter(
        args.train_de,
        min_part_len=args.min_part_len,
        min_part_freq=args.min_part_freq,
        min_word_len=args.min_word_len,
        max_parts=args.max_parts,
        split_ratio=args.split_ratio,
        use_bridges=(args.use_bridges != 0),
    )
    print(f"[compound_split] valid_parts={len(model[1])}, n_bridges={len(model[2])}, bridge_lens={[len(b) for b in model[2]]}",
          file=sys.stderr)

    cache = {}
    for inp, outp in zip(args.in_files, args.out_files):
        n_tok = 0
        n_split = 0
        n_added = 0
        with open(inp, "r", encoding="utf-8") as fin, open(outp, "w", encoding="utf-8", newline="\n") as fout:
            for line in fin:
                toks = line.split()
                out_toks = []
                for w in toks:
                    n_tok += 1
                    ps = split_word(w, model, cache)
                    if len(ps) > 1:
                        n_split += 1
                        n_added += len(ps) - 1
                        if args.mark_parts:
                            for idx, p in enumerate(ps):
                                out_toks.append(p + "@@" if idx + 1 < len(ps) else p)
                        else:
                            out_toks.extend(ps)
                    else:
                        out_toks.append(w)
                fout.write(" ".join(out_toks) + "\n")
        print(f"[compound_split] {inp}: toks={n_tok}, split_toks={n_split} ({100*n_split/max(1,n_tok):.2f}%), added_toks={n_added}",
              file=sys.stderr)


if __name__ == "__main__":
    main()
