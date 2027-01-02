"""Whole-utterance permutation-invariant SI-SDR improvement on Libri2Mix."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from hlbench.prediction import InvalidPredictionError, scoring

from module_si_sdr import si_sdr


def evaluate(mixture, references, estimates):
    """Use Asteroid's pb_bss_eval SI-SDR for both permutations and the input."""
    pairwise = si_sdr(references[:, None], estimates[None, :])
    direct = pairwise.diagonal()
    swapped = pairwise[:, ::-1].diagonal()
    swap = bool(swapped.mean() > direct.mean())
    selected = swapped if swap else direct
    original = si_sdr(references, mixture)
    return dict(score=float((selected - original).mean()),
                input_si_sdr=float(original.mean()), output_si_sdr=float(selected.mean()),
                s1_improvement=float(selected[0] - original[0]),
                s2_improvement=float(selected[1] - original[1]), swap=swap)


def load_example(root, pred, name):
    x, rate = sf.read(root / "test" / "input" / name)
    refs = np.stack([sf.read(root / "private" / subdir / name)[0] for subdir in ("s1", "s2")])
    if rate != 8000 or x.ndim != 1 or refs.shape != (2, len(x)):
        raise ValueError(f"Invalid reference data for {name}")
    output = pred / Path(name).with_suffix(".f32")
    if output.is_symlink() or not output.is_file() or output.stat().st_size != 8 * len(x):
        raise InvalidPredictionError(f"Expected two raw float32 waveforms of length {len(x)} in {output}")
    y = np.fromfile(output, dtype="<f4").reshape(2, -1)
    if not np.isfinite(y).all():
        raise InvalidPredictionError(f"Nonfinite output in {output}")
    return x, refs, y.astype(np.float64)


def score(root, pred, out):
    with (root / "private" / "ids.csv").open(newline="") as f:
        index = list(csv.DictReader(f))
    names = {Path(r["filename"]).with_suffix(".f32").name for r in index}
    if not names or len(names) != len(index):
        raise ValueError("Invalid speech reference index")
    if names != {p.name for p in pred.iterdir()}:
        raise InvalidPredictionError(f"Output must contain exactly {len(index)} corresponding .f32 files")
    results = []
    for row in index:
        x, refs, y = load_example(root, pred, row["filename"])
        results.append(dict(**row, samples=len(x), **evaluate(x, refs, y)))
    gain = np.array([r["score"] for r in results])
    metrics = dict(metric="SI-SDRi (dB)", score=float(gain.mean()), n=len(index),
                   input_si_sdr=float(np.mean([r["input_si_sdr"] for r in results])),
                   output_si_sdr=float(np.mean([r["output_si_sdr"] for r in results])),
                   median_si_sdri=float(np.median(gain)),
                   improved_mixtures=int((gain > 0).sum()))
    groups = json.loads((root / "private/pair_groups.json").read_text())
    for label in ("same", "different"):
        subset = [row["score"] for row in results if groups[row["filename"]] == label]
        if subset:
            metrics[f"{label}_recorded_sex"] = {"n": len(subset), "si_sdri": float(np.mean(subset))}
    out.mkdir(parents=True, exist_ok=True)
    with (out / "per_mixture.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    examples = []
    # Include low, median and high outcomes with matched channels for listening.
    for quantile in (0.1, 0.5, 0.9):
        r = results[np.argsort(gain, kind="stable")[round(quantile * (len(gain) - 1))]]
        x, refs, y = load_example(root, pred, r["filename"])
        if r["swap"]:
            y = y[::-1]
        base = Path(r["filename"]).stem
        artifacts = {}
        for label, wave in [("mix", x), ("gold", refs.T), ("prediction", y.T)]:
            path = out / f"{base}_{label}.wav"
            # Reserve headroom for large predictions in listening copies only.
            sf.write(path, wave / max(1.0, np.max(np.abs(wave))), 8000, subtype="PCM_16")
            artifacts[label] = path.name
        examples.append(dict(**r, quantile=quantile, **artifacts))
    (out / "examples.json").write_text(json.dumps(examples, indent=2, allow_nan=False) + "\n")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("root", "pred", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    with scoring():
        print(json.dumps(score(args.root, args.pred, args.out), allow_nan=False))
