"""Paired BLEU differences against a control, resampling entire TED documents."""
import argparse
import json
from pathlib import Path
import tarfile

import numpy as np
from sacrebleu.metrics import BLEU
from prepare import HASHES, TEST, sha
from score import read_predictions


def documents(archive):
    if sha(archive) != HASHES["de-en.tgz"]:
        raise ValueError("Wrong release archive")
    docs, parts = [], {}
    offset = 0
    with tarfile.open(archive) as release:
        for part in TEST:
            start = offset
            with release.extractfile(f"de-en/IWSLT14.{part}.de-en.de.xml") as f:
                for line in f:
                    if b"<doc " in line:
                        docs.append([])
                    if b"<seg id" in line:
                        docs[-1].append(offset)
                        offset += 1
            parts[part] = list(range(start, offset))
    if len(docs) != 57 or not all(docs) or offset != 6750:
        raise ValueError("Unexpected document boundaries")
    return docs, parts


def compare(root, pred, control, cache):
    docs, groups = documents(cache/"de-en.tgz")
    source = (root/"test/source.de").read_text().splitlines()
    gold = (root/"private/reference.en").read_text().splitlines()
    train = set((root/"train/source.de").read_text().split())
    long = [i for i,s in enumerate(source) if len(s.split()) >= 30]
    groups.update(long_30plus=long, unseen_token=[i for i,s in enumerate(source) if set(s.split())-train])
    systems = [read_predictions(q/"predictions.en", len(gold)) for q in (control, pred)]
    metric = BLEU(tokenize="none", lowercase=True, smooth_method="none", force=True)
    def score(h, ids):
        return metric.corpus_score([h[i] for i in ids], [[gold[i] for i in ids]])
    def stats(h, ids):
        m = score(h, ids)
        return [m.sys_len, m.ref_len, *m.counts, *m.totals]
    def corpus(rows):
        return np.array([BLEU.compute_bleu(r[2:6], r[6:10], r[0], r[1], smooth_method="none").score
                         for r in rows.tolist()])
    weights = np.random.default_rng(29).multinomial(len(docs), [1/len(docs)]*len(docs), size=4000)
    scored = []
    all_scores = []
    for h in systems:
        values = np.array([stats(h, ids) for ids in docs])
        actual = score(h, range(len(gold))).score
        np.testing.assert_allclose(corpus(values.sum(axis=0, keepdims=True)), actual)
        scored.append(corpus(weights @ values))
        all_scores.append(actual)
    result = dict(documents=len(docs), samples=len(weights), control=all_scores[0], agent=all_scores[1],
                  difference=all_scores[1]-all_scores[0],
                  difference_95pct=np.percentile(scored[1]-scored[0], [2.5,97.5]).tolist(),
                  subsets={})
    for key, ids in groups.items():
        base, agent = [score(h, ids).score for h in systems]
        result["subsets"][key] = dict(n=len(ids), control=base, agent=agent, difference=agent-base)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root","pred","control","cache"):
        p.add_argument("--"+k, type=Path, required=True)
    print(json.dumps(compare(**vars(p.parse_args())), indent=2, allow_nan=False))
