# Check a result

You can check the numerical evidence without executing any submitted program. Use a separate trusted Docker host to reproduce predictions or run a new model. Keep raw data, cases, logs and provider handles local. See [data terms](../DATA.md) and [execution precautions](../SECURITY.md).

## 1. Verify published records offline

From `editions/0.2.0/` with Python 3.10 or newer on Linux or macOS, run

```sh
python3 -B verify.py
python3 -B evidence/verify.py
python3 -B research/studies/reproductions/verify.py
python3 -B research/studies/authoring/summarize.py --check research/studies/authoring/summary.json
python3 -B research/studies/authoring/catalogue.py --check
```

Use the same commands for both snapshot sizes. The verifier checks the exact set of attempts against the [frozen plan](../suites/ml-classics/rules.json) and the `published_waves` field in [results.json](../suites/ml-classics/results.json). One wave requires every first start, including unsuccessful attempts. Two waves require all 72 attempts from this protocol. The final command checks the [human-readable results](../trials/README.md). The development flag `--partial` cannot waive a declared release's checks.

The first check binds the [protocol](../suites/ml-classics/METHODS.md), prompts, implementation, billing, nominations, selected files, grades and table denominators. The second checks the earlier, turn-limited pilot and historical comparisons. The third compares fresh replays against that archive. The fourth reconstructs [delivery, timing and resource totals](../research/studies/authoring/README.md) from the trial records. A matching file digest establishes consistency within the release. It cannot independently attest a model service, rule compliance, or a fresh run. The checks do not inspect your credentials.

To check the radar refits, use Python with NumPy as described in [the radar analysis guide](../research/studies/refit/analysis/REPRODUCE.md). Historical full-test results and the timed pilot use different test counts. Keep their original denominators.

See the [release replay checks](../research/studies/authoring/ACCEPTANCE.md) for a separate reconstruction of every delivered timed program. The first command also checks its program, input, resource and grade records. The extra measurements never enter the official means.

## 2. Rebuild one score

This example checks the [historical pilot](../research/studies/reproductions/README.md). **For this section only, change to the repository root** to use the matching historical driver. The 0.2.0 driver has a different digest. A pilot `--compare` run using 0.2.0 will report that difference even with identical outputs.

Start with the [radar baseline](../tasks/rain/README.md) on 256 test events. Allow four CPU cores, 16 GiB for the Linux container and about 3.5 GB of downloads. Each `--out` must name a directory that does **not yet exist**. The parent below is unique to this check.

```sh
umask 077
docker build -t hlbench:1 .
docker image inspect --format '{{.Id}}' hlbench:1
python3 -B -m hlbench prepare rain
mkdir -p results
R=$(mktemp -d "$PWD/results/radar.XXXXXX")
python3 -B -m hlbench evaluate rain --data data/rain/pilot \
  --solution tasks/rain/baseline --out "$R/control"
python3 -B research/studies/reproductions/verify.py --compare rain-base "$R/control"
```

Expect **0.34961 CSI-M** for optical flow. The [comparison](../research/studies/reproductions/README.md) checks your actual prediction bytes against the pilot and reports image differences separately. The recorded baseline took 49 solver seconds. To try the historical forest in the same shell, allow more time (1,652 solver seconds in our replay, **0.44804 CSI-M**).

```sh
python3 -B -m hlbench evaluate rain --data data/rain/pilot \
  --solution evidence/pilot/rain-01/solution --out "$R/agent"
python3 -B research/studies/reproductions/verify.py --compare rain-01 "$R/agent"
```

## 3. Replay a published timed trial

Return to `editions/0.2.0/`. Inspect [luna-speech-1](../trials/luna-speech-1/solution/) and check the [data terms](../DATA.md) and [task guide](../tasks/speech/README.md) before executing any source. This example selects the first qualifying speech program in registered order, falling back to the first qualifying program across tasks. The choice uses delivery and eligibility, independent of the grade's magnitude.

Freeze your local task fingerprint. The campaign-wide `freeze.json` contains all six tasks and cannot be passed directly to `--frozen`.

```sh
set -eu
umask 077
docker build -t hlbench:1 .
trial=luna-speech-1
python3 -B -m hlbench prepare speech
mkdir -p results
S=$(mktemp -d "$PWD/results/speech.XXXXXX")
python3 -B -m hlbench.judge fingerprint speech --data data/speech/pilot > "$S/fingerprint.json"
python3 -B -m hlbench.judge replay speech --data data/speech/pilot \
  --solution "trials/$trial/solution" --frozen "$S/fingerprint.json" --out "$S/grade"
python3 -B verify.py --compare "$trial" "$S/grade"
```

The last command checks the local judge record, source, metric file and prediction bytes. It exits successfully for identical numeric grades, complete metric records and prediction indexes. It reports differences in image, data, manifest or permutation separately. A match on outputs alone does not establish identical inputs. A valid result on a fresh gallery can differ. Local files stay on the operator's machine.

Compare `$S/grade/gate.json` with `gate` in the [published receipt](../trials/luna-speech-1/receipt.json). Check source, metric, count, grade and prediction digest. Record any differences in image, hardware or [data provenance](../research/studies/reproductions/README.md#check-this-record). For new attempts, [freeze before development](OPERATORS.md).

## 4. Test the harness

```sh
python3 -B -m unittest discover -s tests -v
HL_DOCKER_TEST=1 python3 -B -m unittest discover -s tests -v
docker run --rm --network none -v "$PWD/tasks:/bench/tasks:ro" hlbench:1 \
  bash -ec 'for t in /bench/tasks/*/; do (cd "$t" && python -B -m unittest discover -s . -v); done'
```

The tests use synthetic data and mocked billing. The Docker checks exercise real development, nomination, recovery, no-network replay, timeout cleanup and judge separation. Two full-data checks are optional and require prepared data.

```sh
HL_DOCKER_TEST=1 HL_PARTICIPANT_TEST_DATA="$PWD/data/translation/pilot" \
  python3 -B -m unittest discover -s tests -p test_participant.py -v
docker run --rm --network none -e ENWIK8_ROOT=/data \
  -v "$PWD/tasks/compression:/adapter:ro" -v "$PWD/data/compression/pilot:/data:ro" \
  -w /adapter hlbench:1 python -B -m unittest discover -s . -v
```

If a result changes, retain both runs. Compare the data, processor, image and source before diagnosing the algorithm. Report the first differing stage without posting raw examples.
