"""Scripted author for the Harbor demo. No provider calls."""

import json

# Fit once during development. Replay must receive the frozen vocabulary.
LEARN = """set -eu
test ! -e /data/private
if [ -z "${TEST_DIR:-}" ]; then
    test ! -e /output/predictions.en
fi
python - <<'CODE'
from collections import Counter, defaultdict
import gzip
import json
import os
from pathlib import Path

table = Path("vocab.gz")
if "TEST_DIR" in os.environ:
    counts = defaultdict(Counter)
    with open("/data/train/source.de") as source, open("/data/train/reference.en") as target:
        for x, y in zip(source, target):
            a, b = x.split(), y.split()
            if len(a) == len(b):
                for s, t in zip(a, b):
                    counts[s][t] += 1
    vocab = {s: c.most_common(1)[0][0] for s, c in counts.items()}
    table.write_bytes(gzip.compress(json.dumps(vocab).encode(), mtime=0))
vocab = json.loads(gzip.decompress(table.read_bytes()))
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
            background=False,
            command=f"""set -eu
test ! -e /data/test
test ! -e /data/private
test ! -e /data/manifest.json
test -r /methods-guide.md
test ! -w /methods-guide.md
test ! -e /adjudication-guide.md
cat > run.sh <<'PROGRAM'
{program}PROGRAM
TEST_DIR=/data/dev bash run.sh
sacrebleu /data/dev/reference.en -i /output/predictions.en -m bleu -lc -tok none -s none --force -b
""",
        ),
    )


def nominate(approach, result, files):
    if result.get("exit") != 0 or result["timeout"] or result["oom"]:
        raise RuntimeError("Development failed. Inspect the private shell receipt.")
    score = float(result["output"].strip())
    print(f"{approach} earned {score:.2f} development BLEU.", flush=True)
    return score, dict(
        name="nominate",
        arguments=dict(
            files=files,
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
                if event["turn"] == 2:
                    score, call = nominate(
                        "Positional counts saved as vocab.gz", result, ["run.sh", "vocab.gz"]
                    )
                else:
                    score, call = nominate("Copying", result, ["run.sh"])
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
            calls=[dict(call, id=str(event["turn"]))],
        )


if __name__ == "__main__":
    raise SystemExit("Prepare with python -m hlbench job demo and launch with harbor run -c JOB/job.json")
