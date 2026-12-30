# ML Classics for Harbor

**Experimental local integration for Harbor 0.32.0.** The published campaign ran with the ML Classics controller directly. The [six Linux checks](LINUX.md) and [paired records](paired.json) cover the frozen 0.2.0 splits. The [earlier diagnostics](VERIFICATION.md) used a different setup.

Run a single local ML Classics trial through **Harbor 0.32.0**. The generated job uses a custom external agent, environment and verifier. Harbor starts the trial, transfers a selection receipt and records the native reward. The unmodified ML Classics controller runs development. Its evaluator starts fresh offline Docker containers for fitting, prediction and private scoring.

Use `harbor run -c …/job.json`. The packages require this checkout and these plugins. Plain `harbor run -p … -a codex`, hosted sandboxes and Harbor regrading are unsupported. No dataset, trained asset, oracle, password or Docker socket is packaged. See the [support matrix and test evidence](ASSESSMENT.md) before interpreting a score.

**Cancellation.** Stopping the Harbor job or hitting an outer timeout can leave an operator thread, child process or paid request running. Inspect the original worker, ledger and provider status before attempting recovery. Do not relaunch a new attempt to recover a pending call. Give any custom driver its own service timeout. See the [Harbor trial lifecycle](https://github.com/harbor-framework/harbor/blob/v0.32.0/src/harbor/trial/trial.py#L962-L971) and [Python cancellation behavior](https://docs.python.org/3.12/library/concurrent.futures.html#concurrent.futures.Future.cancel).

## Run the free example

Start in `editions/0.2.0/` in the combined repository with [uv](https://docs.astral.sh/uv/getting-started/installation/) and Docker running Linux containers. The example uses two invented translation pairs and needs no dataset or API key. Harbor runs on the host in a separate Python 3.12 environment. The solver and judge use the locked Python 3.11 image.

Build the image once if you do not already have `hlbench:1`. See the [operator guide](../../docs/OPERATORS.md) for host requirements.

```sh
docker build -t hlbench:1 .
```

Install the optional adapter dependencies. Run the remaining commands in the same shell.

```sh
umask 077
D="$PWD/integrations/harbor"
mkdir -p "$D/work"
export UV_CACHE_DIR="$D/work/cache" PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export HARBOR_TELEMETRY=0 LITELLM_LOCAL_MODEL_COST_MAP=True
test -x "$D/.venv/bin/python" || uv venv --python 3.12 "$D/.venv"
uv pip install --python "$D/.venv/bin/python" -r "$D/requirements.txt"
export PATH="$D/.venv/bin:$PATH"
```

Each demo gets a fresh directory. Repeat this block to check the installation again.

```sh
DEMO=$(mktemp -d "$D/work/demo.XXXXXXXX")
python -m integrations.harbor.adapter --out "$DEMO/run"
harbor run -c "$DEMO/run/job.json"
cat "$DEMO"/run/jobs/check/*/verifier/native.json
```

Look for `status=scored`, `metric=BLEU`, `n=2`, a score near 100 and `usd=0`. The [local author](../../examples/participant/demo.py) nominates twice, restores snapshot 2 and finishes. This synthetic check has `eligibility=unavailable` by design. The prepared-data judge requires 6,750 real segments. If the image has a different name, add `--image IMAGE_ID` when generating the demo job.

## Run a prepared task

First review [data access](../../DATA.md) and [operating precautions](../../docs/OPERATORS.md). Prepare each authorized pilot dataset once, keep all four splits private and retain a trusted fingerprint outside every guest mount. Use the same fresh Flickr8k order across a comparison. The standard image defaults to `hlbench:1`. Compression requires the pinned [lean image](../../hlbench/judge.py). Set the appropriate local image at fingerprint time if necessary.

```sh
T=translation
DATA="$D/work/data/$T"
FP="$D/work/$T.json"
# For a new preparation only. Keep prior fingerprints immutable.
python -m hlbench prepare "$T" --root "$DATA" --cache "$D/work/cache/$T"
(set -C; python -m hlbench.judge fingerprint "$T" --data "$DATA" > "$FP")

python -m integrations.harbor.adapter --out "$D/work/check-$T" \
  --task "$T" --data "$DATA" --frozen "$FP"
harbor run -c "$D/work/check-$T/job.json"
cat "$D"/work/check-"$T"/jobs/check/*/verifier/native.json
```

Choose `translation`, `rain`, `vision`, `speech`, `detection` or `compression`. The default prepared run uses a [fixed local diagnostic](fixed.py). Only the translation diagnostic performs model selection. Change the mode by adding one of the following to the **adapter** invocation.

| Mode | Additional arguments | Meaning |
|---|---|---|
| External author | `--driver examples.participant.demo:Script --model script-v1 --provider local --effort none` | Free translation example. Replace the factory with a trusted operator callback for another local participant. |
| Frozen replay | `--solution /absolute/attempt/solution --source-sha256 DIGEST` | Supply the selected inventory digest from the trusted nomination and the adjacent `submission.json`. Creates no development attempt. |
| Original controller | `--campaign DIR --model ALIAS --account LABEL --wave 1` | **Can incur provider charges when the job runs.** For a separately authorized local campaign only. |

A driver is an operator-installed Python factory returning a callable for the [JSON Lines contract](../../examples/participant/README.md). It executes on the trusted host. Never import a participant submission as a driver. The external path accepts zero-cost replies and declares identity and usage as unverified. Only the controller's supplied messages and tools may reach the author. Keep credentials and continuation handles on the operator side.

For the original controller, use a dedicated campaign directory with `freeze.json` from `hlbench.classics freeze`. The supplied task fingerprint must agree. Before starting the job, complete the [live preflight](../../docs/OPERATORS.md#paid-runs) for the same campaign, model and account. It makes paid test calls. Harbor reserves the attempt directory before the controller checks the receipts. The controller uses that campaign's attempts, sessions and shared ledger. Set `HEURISTICML_ACCOUNTS_FILE` to the absolute path of a private operator file outside job, data and session directories. Only `hlbench.classics` reads the file. Never put keys in Harbor config, task files, command strings or environment mounts. The model alias, effort, tier, funding and two-wave rules are those of the [frozen protocol](../../suites/ml-classics/METHODS.md).

A fresh job refuses an existing controller attempt. After reconciling an interruption and confirming the original worker is inactive, generate a **new Harbor job directory** with the identical campaign, task, model, account, wave and data plus `--resume`. This re-enters the original running attempt. No automatic Harbor retry or repeat of an ambiguous shell action is allowed. Inspect private records if a launch failed before state initialization. The JSON Lines path has no automatic recovery.

## Inspect the result

- Use `jobs/check/<trial>/verifier/native.json` for the individual outcome, units, direction, actual and expected sample counts, eligibility and resource evidence. Check the trial's `result.json` for exceptions. A controller exception can prevent verification. Never infer success from the CLI exit code alone.
- Numeric grades use the original metric name in `reward.json` and `VerifierResult`. Lower bits per byte is better. A real zero survives. An ungraded trial has no reward file and null rewards. Harbor's reward count can then show zero trials. Keep the attempt, failure reason and any charges. Never combine job means across tasks or use them for the release comparison.
- The Harbor artifact contains only `selection.json`. The mutable workspace, source, controller transcript, receipts, predictions, raw grader logs and examples stay in the operator's private storage. Inspect `private/attempt` or the original campaign, and `private/evaluation/gate.json` for prepared replays. Keep the whole job private.
- A score cannot decide eligibility. Apply the [method rules](../../suites/ml-classics/participant.md) and [review precedents](ASSESSMENT.md#review-and-reporting) to all experiments. No adapter command edits the suite results.

## Verify the integration

Run the first five commands below after setup. The final command also needs the prepared task variables `T`, `DATA` and `FP` from above. Give each new job a fresh output path.

```sh
python -m integrations.harbor.adapter --packages-only --out "$D/work/bundle"
harbor lint "$D"/work/bundle/tasks/*
python -m unittest -v integrations.harbor.test_adapter
python -m integrations.harbor.parity --out "$D/work/direct-vs-harbor"
python -m integrations.harbor.parity --case invalid --out "$D/work/missing-output"
python -m integrations.harbor.parity --task "$T" --data "$DATA" --frozen "$FP" \
  --out "$D/work/paired-$T"
```

The [parity check](parity.py) runs the repository driver and evaluator directly, then starts an independent `harbor run`. It fails on any discrepant submission, checkpoint, stage, prediction, grade or failure status. Each passing comparison writes `parity.json`. Additional synthetic cases are `zero`, `error` and `refused`. Prepared compression with `--case invalid` deliberately truncates the reconstruction.

With local `$D/work/data/translation` and `$D/work/translation.json`, set `ML_CLASSICS_TEST_ROOT="$D/work"` for the unit test command to include the original-controller interruption rehearsal. It uses a mock account and a scripted transport. All prices printed by that test are simulated.
