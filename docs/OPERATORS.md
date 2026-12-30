# Run a participant

An operator controls the session, holds the budget and launches the independent judge. The author sees a task statement, a clock, allowed tools and its own development results. Only the judge reads reference answers. Run a model outside the development container and transmit only the protocol messages. Never share the operator's terminal, Docker socket, API credentials, full repository, logs or previous results with it.

See [what a grade can tell a lab](MEASUREMENT.md) for the limits of the comparison.

**Using Harbor?** Follow the [local Harbor 0.32.0 quickstart](../integrations/harbor/README.md#run-the-free-example) to run the key-free example with `harbor run -c`. The generated job uses the ML Classics controller and independent judge. [Paired checks](../integrations/harbor/LINUX.md) compare those results with direct execution.

## Start with a local rehearsal

Use a dedicated Linux x86-64 Docker host, Python 3.10+ for orchestration, a non-root operator and a clean working directory. Reserve four CPU cores and 16 GiB per active solver plus host headroom. The small demo checks the complete interaction without a paid request. It uses synthetic translation examples and cannot enter the results table.

```bash
docker build -t hlbench:1 .
python3 -B -m hlbench doctor
python3 -B examples/participant/demo.py --out "$PWD/results/operator-demo"
```

The environment check uses [Docker engine metadata](https://docs.docker.com/reference/cli/docker/system/info/) and a [network-disabled](https://docs.docker.com/engine/network/drivers/none/) probe in your trusted image. It checks active interfaces and routes, all 49 package versions and the execution architecture. Add `--task compression` to check the lean image, and `--strict` to fail the check when a required resource is missing.

**For one real task**, follow the [participant example](../examples/participant/README.md). Bring a model adapter and one prepared split, normally `data/<task>/pilot`. The bridge uses the same tool schemas, time and nomination rules as the built-in controllers. Verify provider identity and usage yourself. Record differences in context handling, harness, service tier or feedback. The turn-limited `hlbench external` and `hlbench agent` commands support historical workflows only.

If the Docker bridge is unavailable on Linux, a trusted operator can use `docker build --network=host -t hlbench:1 .` and `python3 -m hlbench prepare rain --host-network`. This grants host networking to trusted preparation code. Use only reviewed sources with this option. Solver, development and judge containers remain offline. A populated cache plus `prepare --offline` avoids network access during preparation.

## Recreate the timed comparison

Read the [study protocol](../suites/ml-classics/METHODS.md), [participant rules](../suites/ml-classics/participant.md), [data conditions](../DATA.md) and [execution precautions](../SECURITY.md) first. The built-in `classics freeze` requires **all six** task fingerprints even if you launch one attempt. This single-host example uses a fresh campaign directory and prepares each split under `$C/data/<task>`. The fingerprint covers private labels without sending them to the author.

```bash
set -eu
umask 077
C="$PWD/work/classics"
mkdir -p "$C/fingerprints" "$C/sessions"
lean=python:3.11@sha256:8ce0c4b7bad2a0939d3fe311e30f1f12b491b0ba335fe1f2daa1b99894588503
docker pull "$lean"
for task in rain translation vision speech detection compression; do
  python3 -B -m hlbench prepare "$task" --root "$C/data/$task"
  python3 -B -m hlbench.judge fingerprint "$task" --data "$C/data/$task" \
    > "$C/fingerprints/$task.json"
done
python3 -B -m hlbench.classics freeze --fingerprints "$C/fingerprints" --out "$C/freeze.json"
```

A fresh Flickr8k preparation generates new assignments. Use the *same* prepared root across the new comparisons and keep the orders secret. A clean image build can also have a different image ID. Record your own manifest and verify it before each replay. The [archived manifest](../suites/ml-classics/freeze.json) describes the recorded experiment.

### Paid runs

One invocation below starts one paid attempt. Keep credentials in a private regular file (mode 0600) outside all mounted directories. Set the following names for the account you use. Never publish the file or its values. The parser accepts one variable assignment per line. Use numeric USD values with no currency symbol.

| Model argument | API | Reasoning request | Account label | Credential variable | Pool ceiling variable |
|---|---|---|---|---|---|
| astra | OpenAI Responses | max | OPENAI | OPENAI_API_KEY | OPENAI_CREDIT_USD |
| opus | Anthropic Messages | max | ANTHROPIC | ANTHROPIC_API_KEY | ANTHROPIC_CREDIT_USD |
| carbon | Google Interactions | high | GEMINI | GEMINI_API_KEY | GEMINI_CREDIT_USD |

Set ceilings from available funded balances after other commitments. The controller cannot infer account-wide spend outside this campaign. For aliases sharing a billing pool, set each alias's `<LABEL>_POOL` to the same uppercase pool name and define a single `<POOL>_CREDIT_USD`. Use one local campaign directory and a single ledger per set of shared funds. The ledger serializes pre-call reservations and settlement. Never start multiple controllers for one attempt.

Review current [OpenAI](https://developers.openai.com/api/docs/models/gpt-6.3-astra), [Anthropic](https://platform.claude.com/docs/en/about-claude/pricing) and [Google](https://aistudio.google.com/docs/pricing#gemini-4-carbon) prices before enabling paid calls. The campaign estimators describe a dated price schedule. Reconfirm cache write rates, long-context thresholds, service availability and data retention. Google announced a Gemini 4 cache billing change for January 12, 2027. Update and version estimators before running a changed tariff.

The key-free demo checks the tool loop only. Before a paid campaign, use your provider client to test a synthetic tool call and continuation. Verify the served model, effort setting, usage and price. Deduct any off-ledger charges from available funds.

```bash
# Paid example. Define ACCOUNTS as the absolute path to your private file first.
python3 -B -m hlbench.classics run --campaign "$C" --freeze "$C/freeze.json" \
  --accounts "$ACCOUNTS" --account OPENAI --model astra --task rain --wave 1 \
  --root "$C/sessions" --data "$C/data/rain"
```

Each trial has its own state and one immutable source tree per nomination. For a remote worker use `--host HOST --repo /absolute/checkout`. In that case `--root` and `--data` are absolute worker paths. Keep the matching code, prepared data, Docker images and judge on the worker. Keep `--campaign`, `--accounts` and controller state on the trusted client. Transfer only the corresponding task fingerprint for use by the judge. The connection carries requests and filtered results. It does not send provider credentials.

### Judge the last explicit nomination

Check the terminal status. A running trial has no final result. If there is no selected source, record non-delivery. A refusal after a nomination preserves that source. In the [trial table](../suites/ml-classics/results.csv), an exclusion or replay failure takes precedence over the development stop reason. Consult the individual receipt for all three. Count grades only when `status=scored` and `eligibility=eligible`. On a single host the following example resolves the snapshot from the controller record.

```bash
set -eu
trial=astra-rain-1
selected=$(python3 - "$C/attempts/$trial/state.json" <<'PY'
import json, sys
state = json.load(open(sys.argv[1]))
if state["status"] != "delivered" or not state["active"]:
    raise SystemExit("No final delivery")
print(state["active"])
PY
)
python3 -B -m hlbench.judge replay rain --data "$C/data/rain" \
  --solution "$C/sessions/$trial/snapshots/$selected/solution" \
  --out "$C/grades/$trial" --frozen "$C/fingerprints/rain.json"
```

Keep the original report. Confirm that `gate.json` matches the selected source digest, that native output checks pass and that all recorded methods comply with the [review policy](ELIGIBILITY.md). Report timeouts and OOM flags separately and keep both when they coincide. A real zero from a valid program is a score. Missing submissions, refusals, invalid files and judge faults require different dispositions.

### Recovery

Stop on a data fingerprint, service identity or price mismatch. Inspect the incident in private. An identical invocation can resume the same attempt using its persisted controller lock, workspace, pending request handle and call history. Historical turn-based `--resume` flags do not apply. Do not relaunch from a new folder to improve a score. Confirm the old worker is inactive and all ambiguous actions have been reconciled. Retrieving an existing background request is distinct from paying for a new generation. Do not remove holds without a matching resolution. Preserve all aborted, recovered and non-delivered trials for the denominator.
