"""Exercise the live participant loop with a tiny scripted author and no provider calls."""

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

if __package__:
    from .driver import run
else:
    from driver import run

# The submitted program fits a vocabulary from public training pairs on every run.
LEARN = """set -eu
test ! -e /data/private
if [ -z "${TEST_DIR:-}" ]; then
    test ! -e /output/predictions.en
fi
python - <<'CODE'
from collections import Counter, defaultdict
import os
from pathlib import Path

counts = defaultdict(Counter)
with open("/data/train/source.de") as source, open("/data/train/reference.en") as target:
    for x, y in zip(source, target):
        a, b = x.split(), y.split()
        if len(a) == len(b):
            for s, t in zip(a, b):
                counts[s][t] += 1
vocab = {s: c.most_common(1)[0][0] for s, c in counts.items()}
test = Path(os.environ.get("TEST_DIR", "/data/test")) / "source.de"
with test.open() as src, open("/output/predictions.en", "w") as out:
    for line in src:
        print(" ".join(vocab.get(w, w) for w in line.split()), file=out)
CODE
"""

COPY = 'set -eu\ncp "${TEST_DIR:-/data/test}/source.de" /output/predictions.en\n'


def develop(program):
    return dict(
        name="shell",
        arguments=dict(
            seconds=0,
            command=f"""set -eu
test ! -e /data/test
test ! -e /data/private
test ! -e /data/manifest.json
cat > run.sh <<'PROGRAM'
{program}PROGRAM
TEST_DIR=/data/dev bash run.sh
sacrebleu /data/dev/reference.en -i /output/predictions.en -m bleu -lc -tok none -s none --force -b
""",
        ),
    )


def nominate(approach, result):
    if result.get("exit") != 0 or result["timeout"] or result["oom"]:
        raise RuntimeError("Development failed. Inspect the private shell receipt.")
    score = float(result["output"].strip())
    print(f"{approach} earned {score:.2f} development BLEU.", flush=True)
    return score, dict(
        name="nominate",
        arguments=dict(
            files=["run.sh"],
            approach=approach,
            compliance="Token counts or literal copying. No gradient updates, neural methods or external data.",
            development=f"{score:.2f} development BLEU. No development labels used for fitting.",
            limitations="No reordering or context model.",
        ),
    )


class Script:
    def __init__(self):
        self.scores = []
        self.snapshots = []

    def __call__(self, event):
        if event["turn"] == 1:
            call = develop(LEARN)
        else:
            feedback = json.loads(event["message"]["results"][0]["output"])
            result = feedback["result"]
            if "error" in result:
                raise RuntimeError(result["error"])
            if event["turn"] in (2, 4):
                approach = "Positional counts" if event["turn"] == 2 else "Copying"
                score, call = nominate(approach, result)
                self.scores.append(score)
            elif event["turn"] == 3:
                self.snapshots.append(result["snapshot"])
                call = develop(COPY)
            else:
                if event["turn"] == 5:
                    self.snapshots.append(result["snapshot"])
                chosen = self.snapshots[0 if self.scores[0] >= self.scores[1] else 1]
                op = "finish" if chosen == feedback["clock"]["current_nomination"] else "restore"
                call = dict(name=op, arguments=dict(snapshot=chosen))
        return dict(
            model="script-v1",
            effort="none",
            status="completed",
            usage=dict(input_tokens=0, output_tokens=0),
            usd=0,
            calls=[dict(call, id=str(event["turn"]))],
        )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True, help="A fresh, private attempt directory")
    cli.add_argument("--image", help="Local benchmark image, default hlbench:1")
    cli.add_argument("--data", type=Path, help="Use prepared IWSLT14 data and stop before grading")
    args = cli.parse_args()
    os.umask(0o077)
    out = args.out.resolve()
    options = [
        "translation",
        "--out",
        out,
        "--provider",
        "local",
        "--model",
        "script-v1",
        "--effort",
        "none",
    ]
    options += ["--data", args.data] if args.data else ["--synthetic"]
    if args.image:
        options += ["--image", args.image]
    print(
        "Using prepared IWSLT14." if args.data else "Using invented translation pairs.", flush=True
    )
    with tempfile.TemporaryFile(mode="w+", encoding="utf-8") as log:
        try:
            end = run(options, Script(), log=log)
        except Exception:
            log.seek(0)
            print(log.read(), file=sys.stderr)
            raise
    if end["reason"] != "finished":
        raise RuntimeError(f"Unexpected end ({end['reason']})")
    print(f"Selected snapshot {end['snapshot']} before any hidden grade.", flush=True)
    if args.data:
        print(
            "Prepared data mode. Use the separate trusted replay command when selection is closed."
        )
        return

    # Wait for authoring to exit before starting the independent evaluation.
    fp = json.loads((out / "fingerprint.json").read_text())
    if not fp.get("synthetic"):
        raise RuntimeError("Automatic replay requires synthetic data")
    print("Fitting from the selected source in a fresh container.", flush=True)
    evaluation = out / "evaluation"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "hlbench",
            "evaluate",
            "translation",
            "--image",
            fp["image_id"],
            "--data",
            out / "fixture",
            "--solution",
            out / "solution",
            "--out",
            evaluation,
        ],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    grade = json.loads((evaluation / "metrics.json").read_text())
    if grade["n"] != 2 or grade["metric"] != "BLEU" or not math.isclose(grade["score"], 100):
        raise RuntimeError("Unexpected synthetic grade")
    print(f"Synthetic check passed with {grade['score']:.2f} BLEU on two invented test segments.")
    print(f"Inspect the selection in {out / 'state.json'}")


if __name__ == "__main__":
    main()
