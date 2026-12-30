# Evaluate your own model on ML Classics

A trusted operator supplies one model response at a time. The [controller](../../hlbench/classics.py) runs the tools, tracks the budget and freezes the author's selection. A [separate judge](../../hlbench/judge.py) refits the selected source and scores hidden predictions. The bridge has no grading operation.

## Try it without a key or dataset

Use Python 3.10+ on Linux or macOS and a local Docker engine running Linux containers. Run these commands from `editions/0.2.0/` in the combined repository. If the benchmark image is missing, build it once with `docker build -t hlbench:1 .`. Building the image can require network access. The example runs offline with a local image. Choose an `--out` path that does not yet exist for each run.

```sh
python3 examples/participant/demo.py --out "$PWD/results/demo"
```

The [scripted author](demo.py) learns a word table from two invented sentence pairs. It scores that program on one development sentence, nominates it at turn 2, tries literal copying and nominates that program at turn 4. The development scores are 100 and 0 BLEU. The author restores snapshot 2 and finishes. A separate process refits the table in a clean container and runs the real translation scorer in another container. Expect **100 BLEU on two invented test segments**. This verifies the interface. The [IWSLT14](../../tasks/translation/README.md) release gate requires 6,750 segments and its prepared manifest.

Look in `results/demo/state.json` for the selection and four carried-forward checkpoints, `solution/run.sh` for the selected source and `evaluation/metrics.json` for the synthetic grade. To use a different local image, add `--image IMAGE_ID`. A Docker Desktop VM with less than 16 GiB can run the tiny example while falling short of the comparison budget.

## Check the bridge with prepared data

Confirm your authorization to use the task data and to send any development feedback to the chosen provider. Use a local model if the transfer is unauthorized. Run new submissions on a dedicated, disposable host under a non-root account. The guest receives train and development mounts, a temporary script and its own work and output directories. Keep the host terminal, Docker socket, private labels, repository, provider credentials and attempt directory inaccessible to the author. The [feedback filter](../../hlbench/feedback.py) can miss fragments or transformed data. Review the outbound path.

After reviewing the [IWSLT14 conditions](../../DATA.md), prepare the pilot once. If you already have an authorized split, skip preparation and use its path throughout. The optional scripted run exercises selection without provider requests.

```sh
umask 077
python3 -B -m hlbench prepare translation
python3 -B examples/participant/demo.py --data data/translation/pilot --out results/bridge-check
```

## Connect a model

Start a new controller **process** for each independent attempt. The [Python driver](driver.py) launches it and handles UTF-8 JSON Lines. Implement one trusted callback that maps each event to your provider and returns the normalized reply below. Replace the script entirely for a fresh model attempt. Give the author only the supplied messages and tool definitions. Keep any provider-specific continuation handles and authorization in the callback.

```python
from examples.participant.driver import run

# generate is your operator-side function. See the wire contract below.
options = [
    "translation", "--data", "data/translation/pilot", "--out", "results/my-first",
    "--provider", "local", "--model", "my-model-v1", "--effort", "high",
]
result = run(options, generate)
```

Alternatively, start the same subprocess directly from your adapter. The command below waits for replies on stdin. Only the trusted adapter may write to it. Stdout carries one JSON object per line. Drain the operator log on stderr separately.

```sh
python3 -m hlbench.participant translation \
  --provider local --model my-model-v1 --effort high \
  --data "$PWD/data/translation/pilot" --out "$PWD/results/my-first"
```

The task can be `translation`, `rain`, `vision`, `speech`, `detection` or `compression`. Each uses the prepared pilot split. Use fresh Flickr8k permutations shared across your comparison. Compression requires the [pinned lean image](../../hlbench/judge.py) locally. For a synthetic adapter check replace `--data PATH` with `--synthetic` on translation. It creates its own fixture and appends a size notice to the prompt.

### Wire contract · jsonl-v1

1. Wait for a `generate` event. It contains `turn`, `reset`, `message`, `tools` and `limit`. On `reset: true`, start a fresh conversation with the supplied message and discard prior continuation state. Otherwise continue the current conversation with the new message. For `role: user`, forward `text`. For `role: tool`, forward each `results` item by `id` and `name` with its exact `output` string. That string includes the result and clock. The first message contains the rules and task. Expose the four supplied functions only.
2. Request one response, with at most `limit` output tokens including reasoning. Send exactly one newline-terminated JSON object, at most 8 MiB. The Python driver adds `turn`. A direct adapter echoes the event's turn. The following is an illustrative response for a local model.
3. Wait for the next event. An `end` event contains `status`, `reason`, `turns` and the selected `snapshot` or `null`. Stop generating. A missing terminal event requires operator inspection.

```json
{"turn":1,"model":"my-model-v1","effort":"high","status":"completed","usage":{"input_tokens":1800,"output_tokens":75,"reasoning_tokens":30},"usd":0,"calls":[{"id":"call-1","name":"shell","arguments":{"command":"wc -l /data/train/source.de","seconds":10}}]}
```

- `model` and `effort` must match the CLI labels exactly. Use a pinned served model ID and the configured effort, including `none` if applicable. Record whether effort was returned or only requested. Optional `text` holds visible assistant text. Exclude private reasoning, raw service responses and credentials.
- `status` is `completed`, `incomplete`, `failed` or `refused`. Send all requested calls, including zero or multiple calls. Each has a string `id`, string `name` and decoded `arguments`. Use `null` for unparseable arguments. A completed response needs one valid action to execute. Invalid model actions still consume a turn. Incomplete or failed generations trigger a context reset. A refusal ends the attempt.
- Report nonnegative integer `input_tokens` and `output_tokens`, including cache use in input and reasoning in output. Optional counters are `cached_tokens`, `cache_write_tokens`, `reasoning_tokens` and `context_tokens`. Supply the total context estimate if the provider reports only incremental usage. Otherwise the controller uses input plus output.
- Report actual per-generation `usd`, zero for free execution. Provider authorization, spending approval, metering and validation of the served identity belong to the operator. The bridge never contacts a provider. The adapter must check these independently of the author.

### Funding and interruptions

By default the bridge accepts only free replies. For an already authorized paid attempt set **both** `--budget-usd TOTAL` and `--reserve-usd WORST_CASE_PER_GENERATION`. Include maximum context, output, cache charges and any surcharges in that bound. A local ledger reserves the fixed amount before each request, settles reported charges and stops if the next reservation cannot fit. Enforce the actual account ceiling and shared billing pools in your operator process. Separate attempts have separate ledgers.

Never blindly retry a call or tool. On missing receipts, disconnects or unusable envelopes, stop, reconcile the outstanding charge with the provider and inspect the private state. Pending holds survive. An adapter error or funding interruption exits with code 2. A generation still in flight at the deadline may be billed. Retain its receipt separately. A completed nomination remains selected even if a later generation fails. This one-session bridge has no automatic retry, pause, resume or excluded downtime.

## Replay after selection closes

Keep grades sealed from every authoring session. Review all experiments, including discarded ones, against the [method rules](../../suites/ml-classics/participant.md). On the trusted evaluator, use the same data and image. This example checks the **model attempt** before replay. Set `trial` and `model` to the path and ID used by your adapter.

```sh
set -eu
data="$PWD/data/translation/pilot"
trial="$PWD/results/my-first"
model=my-model-v1
python3 -B - "$trial" "$model" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
state = json.loads((root / "state.json").read_bytes())
if state["model"] != sys.argv[2] or state["task"] != "translation":
    raise SystemExit("Wrong model or task")
if state["status"] != "delivered" or not state["active"]:
    raise SystemExit("Inspect the trial before replay")
sub = json.loads((root / "submission.json").read_bytes())
expected = state["nominations"][str(state["active"])]["source_sha256"]
if (sub["trial"], sub["turn"], sub["source_sha256"]) != (state["id"], state["active"], expected):
    raise SystemExit("Submission differs from the selected nomination")
PY
python3 -B -m hlbench.judge replay translation --data "$data" \
  --solution "$trial/solution" --frozen "$trial/fingerprint.json" \
  --out "$trial/evaluation"
```

To check the prepared scripted run separately, use `results/bridge-check` and `script-v1`. Pass the same `--image` override if used. Inspect `evaluation/gate.json` for status, metric, counts, digests, timing and any failure. Keep the full trial directory private. A numeric grade still requires an [eligibility decision](../../docs/ELIGIBILITY.md).

## What a lab can compare

The [bridge](../../hlbench/participant.py) changes the generation transport within one dedicated process. It runs the same [development loop](../../hlbench/classics.py), [prompt and actions](../../hlbench/protocol.py), and [workspace](../../hlbench/workspace.py). The [ML Classics rules](../../suites/ml-classics/rules.json) give 10,800 seconds, 1,000 generations, 65,536 tokens per generation, rollover at 800,000 estimated tokens, four CPU cores and 16 GiB. The current nomination at closure counts, including a successful restore of an earlier snapshot. Replay allows 3,600 seconds per entry point.

An external attempt is separate from the [registered comparison](../../suites/ml-classics/METHODS.md). Its per-attempt `freeze.json` records the local code, data, image, rules, prompt digest and declared settings with `verified: false`. Retain the adapter revision, host and image details, requested and served model, reasoning and tier, exact generation settings, context handling, usage, price basis, receipts, outages and any deviations. Report both independent starts, delivery, eligibility, native scores and failures. The scripted demo has no model, uses zero tokens and contributes no comparison score.
