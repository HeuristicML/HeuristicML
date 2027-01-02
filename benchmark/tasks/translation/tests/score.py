"""Score pre-tokenized fairseq IWSLT14 with the historical BLEU settings."""
import argparse
import json
import math
from pathlib import Path
import re

from sacrebleu.metrics import BLEU, CHRF

from hlbench.prediction import InvalidPredictionError, scoring


def read_predictions(path, count):
    if path.is_symlink() or not path.is_file():
        raise InvalidPredictionError("predictions.en must be a regular file")
    try:
        text = path.read_bytes().decode("utf-8")
    except UnicodeDecodeError as exc:
        raise InvalidPredictionError("Invalid UTF-8 translation") from exc
    if re.search(r"[\x00-\x09\x0b-\x1f\x7f-\x9f\u2028\u2029\ufeff]", text):
        raise InvalidPredictionError("Use UTF-8, LF line endings and spaces between tokens")
    lines = text.removesuffix("\n").split("\n")
    if len(lines) != count:
        raise InvalidPredictionError(f"Expected {count} lines, got {len(lines)}")
    for i, line in enumerate(lines, 1):
        if not line.strip():
            raise InvalidPredictionError(f"Empty translation on line {i}")
    return lines


def evaluate(root, pred, out):
    source = (root / "test/source.de").read_text(encoding="utf-8").splitlines()
    gold = (root / "private/reference.en").read_text(encoding="utf-8").splitlines()
    if not gold or len(source) != len(gold):
        raise ValueError("Invalid reference alignment")
    output = read_predictions(pred / "predictions.en", len(gold))
    metric = BLEU(tokenize="none", smooth_method="none", lowercase=True, force=True)
    result = metric.corpus_score(output, [gold])
    chrf = CHRF(lowercase=True)
    char_score = chrf.corpus_score(output, [gold])
    if not all(math.isfinite(x) for x in (result.score, char_score.score)):
        raise ValueError("Non-finite translation score")
    metrics = {
        "score": result.score, "metric": "BLEU", "n": len(gold),
        "signature": str(metric.get_signature()),
        "precisions": result.precisions, "matched": result.counts, "total": result.totals,
        "brevity_penalty": result.bp, "hyp_len": result.sys_len, "ref_len": result.ref_len,
        "chrf": char_score.score, "chrf_signature": str(chrf.get_signature()),
        "exact": sum(h.lower().split() == g.lower().split() for h, g in zip(output, gold)),
    }
    # Line numbers let a local reader inspect both sides without republishing TED text.
    examples = []
    for i in range(0, len(gold), max(1, len(gold) // 8)):
        examples.append({
            "id": i + 1, "prediction": output[i][:1000],
            "reference_line": i + 1, "reference_tokens": len(gold[i].split()),
            "length_error": len(output[i].split()) - len(gold[i].split()),
            "chrf": chrf.sentence_score(output[i], [gold[i]]).score,
        })
    out.mkdir(parents=True, exist_ok=True)
    for stem, data in (("metrics", metrics), ("examples", examples)):
        (out / f"{stem}.json").write_text(
            json.dumps(data, indent=2, allow_nan=False, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    print(json.dumps(metrics, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--pred", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    opts = parser.parse_args()
    with scoring():
        evaluate(opts.root, opts.pred, opts.out)
