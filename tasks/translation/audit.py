"""Check the untouched data and cross-score outputs with pinned Moses."""
import argparse
import json
from pathlib import Path
import re
import subprocess

from sacrebleu.metrics import BLEU

from prepare import HASHES, SPLITS, sha
from score import read_predictions


def lines(path):
    return path.read_text(encoding="utf-8").splitlines()


def audit(root, cache, pred, split):
    for name, digest in SPLITS.items():
        if sha(root / name) != digest:
            raise ValueError(f"Reference split mismatch for {name}")
    script = "scripts/generic/multi-bleu.perl"
    if sha(cache / script) != HASHES[script]:
        raise ValueError("Moses script digest mismatch")
    ref = root / ("private" if split == "test" else split) / "reference.en"
    src = lines(root / split / "source.de")
    gold = lines(ref)
    prediction_file = pred / "predictions.en"
    hyp = read_predictions(prediction_file, len(gold))
    # Lowercase explicitly for Unicode. multi-bleu.perl -lc works on bytes.
    proc = subprocess.run(
        ["perl", cache / script, ref.resolve()], check=True, capture_output=True,
        input=("\n".join(hyp).lower() + "\n").encode("utf-8"),
    )
    result = re.fullmatch(rb"BLEU = ([0-9.]+), .*hyp_len=(\d+), ref_len=(\d+)\)\s*", proc.stdout)
    if not result:
        raise ValueError(f"Unexpected Moses output {proc.stdout!r}")
    expected, hyp_len, ref_len = result.groups()
    metric = BLEU(tokenize="none", smooth_method="none", lowercase=True, force=True)
    bleu = metric.corpus_score(hyp, [gold])
    if (abs(bleu.score - float(expected)) > 0.00500001 or bleu.sys_len != int(hyp_len)
            or bleu.ref_len != int(ref_len)):
        raise ValueError(f"Scorer disagreement {proc.stdout!r} vs {bleu}")
    train = set(zip(lines(root / "train/source.de"), lines(root / "train/reference.en"), strict=True))
    seen = {s for s, _ in train}
    dev = set(lines(root / "dev/source.de")) if split == "test" else set()
    fresh = [i for i, s in enumerate(src) if s not in seen and s not in dev]
    novel = metric.corpus_score([hyp[i] for i in fresh], [[gold[i] for i in fresh]])
    print(json.dumps({
        "split": split, "n": len(gold), "score": bleu.score, "moses": proc.stdout.decode().strip(),
        "signature": str(metric.get_signature()), "prediction_sha256": sha(prediction_file),
        "source_in_train": sum(s in seen for s in src),
        "source_in_train_4_tokens_or_less": sum(s in seen and len(s.split()) <= 4 for s in src),
        "source_in_dev": sum(s in dev for s in src) if split == "test" else None,
        "exact_on_seen_source": sum(
            (s in seen or s in dev) and h.lower().split() == g.lower().split()
            for s, h, g in zip(src, hyp, gold, strict=True)
        ),
        "pair_in_train": sum(p in train for p in zip(src, gold, strict=True)),
        "unseen_source_n": len(fresh), "unseen_source_bleu": novel.score,
    }, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--pred", type=Path, required=True)
    parser.add_argument("--split", choices=["dev", "test"], default="test")
    args = parser.parse_args()
    audit(args.root, args.cache, args.pred, args.split)
