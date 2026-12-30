"""Optional independent replay against LibriMix and the PyPI evaluator."""
import argparse
import csv
import importlib.util
import tarfile
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

import prepare
from score import evaluate, load_example

SCRIPT_SHA256 = "e3b12a5f6f6b7278443c3f27fc2f6b8f125e2a5dc2a5da92b5102080ec8c8c94"


def audit_waveforms(root, cache, split):
    import pandas as pd

    script = cache / "create_librimix_from_metadata.py"
    prepare.fetch(script, [prepare.RECIPE], SCRIPT_SHA256)
    spec = importlib.util.spec_from_file_location("original_librimix", script)
    recipe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(recipe)
    label = root / ("private" if split == "test" else split)
    with (label / "ids.csv").open(newline="") as f:
        index = {f"{r['s1']}_{r['s2']}": r["filename"] for r in csv.DictReader(f)}
    subset = split + "-clean"
    archive, _, _ = prepare.get_split(cache, subset, "pilot")
    rows = pd.read_csv(cache / f"libri2mix_{subset}.csv", engine="python")
    if set(rows.mixture_ID) != set(index) or len(rows) != len(index):
        raise ValueError("Prepared IDs disagree with LibriMix")
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        d = Path(tmp)
        for folder in ("mix_clean", "s1", "s2", "noise"):
            (d / folder).mkdir()
        # Use the original directory structure and decoder, independently of prepare.extract.
        with tarfile.open(archive, "r|gz") as tar:
            for member in tar:
                if member.isfile() and member.name.endswith(".flac"):
                    path = d / Path(member.name).relative_to("LibriSpeech")
                    path.parent.mkdir(exist_ok=True, parents=True)
                    path.write_bytes(tar.extractfile(member).read())
        # mix_clean excludes noise. Satisfy the upstream reader with a long
        # silent track that cannot shorten the minimum-duration mixture.
        sf.write(d / "blank.wav", np.zeros(16000 * 60), 16000)
        for _, row in rows.iterrows():
            row["noise_path"] = "blank.wav"
            [(key, _, mixture, refs, noise, _, _)] = recipe.process_utterance(
                2, d, d, 8000, "min", ["s1", "s2", "mix_clean"], d, row)
            for src, dst in zip([mixture, *refs], [root / split / "input", label / "s1", label / "s2"]):
                if Path(src).read_bytes() != (dst / index[key]).read_bytes():
                    raise ValueError(f"WAV mismatch on {dst / index[key]}")
                Path(src).unlink()
            Path(noise).unlink()
    print(f"{split}: {len(rows) * 3} byte-identical WAVs", flush=True)


def audit_metric(root, pred):
    from pb_bss_eval import InputMetrics, OutputMetrics

    with (root / "private" / "ids.csv").open(newline="") as f:
        names = [r["filename"] for r in csv.DictReader(f)]
    errors, improvements = [], []
    for name in names:
        x, s, y = load_example(root, pred, name)
        observed = evaluate(x, s, y)["score"]
        common = dict(speech_source=s, sample_rate=8000, enable_si_sdr=True)
        baseline = InputMetrics(observation=x, **common).si_sdr.mean()
        separated = max(OutputMetrics(speech_prediction=order, compute_permutation=False,
                                      **common).si_sdr.mean() for order in (y, y[::-1]))
        improvements.append(separated - baseline)
        errors.append(abs(observed - improvements[-1]))
    print(dict(mixtures=len(names), upstream_mean=np.mean(improvements), max_error=max(errors)))
    np.testing.assert_allclose(errors, 0, atol=1e-10)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--cache", type=Path, help="Check test and dev audio with the original generator")
    parser.add_argument("--pred", type=Path, help="Check predictions with pb_bss_eval wrappers")
    args = parser.parse_args()
    if args.cache:
        for split in ("test", "dev"):
            audit_waveforms(args.root, args.cache, split)
    if args.pred:
        audit_metric(args.root, args.pred)
    if not (args.cache or args.pred):
        parser.error("Specify --cache and/or --pred")
