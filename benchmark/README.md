# ML Classics 0.4.0 · Research Preview

HeuristicML measures the program an agent can deliver under a fixed development budget. A native [Harbor](https://docs.harborframework.com/) trial runs the selected program on hidden inputs. It returns a numeric reward, a participant outcome without a score, or an infrastructure incident. A [blind review](#method-review) determines eligibility for comparisons.

[Datasets and terms](../DATA.md) · [Contribute a task](TASKS.md) · [Connect a model](examples/participant/README.md) · [Scientific protocol](suites/ml-classics/METHODS.md) · [Deployment](CPU.md) · [Verification](VERIFICATION.md)

## Run your own Harbor agent

From the repository root, point Harbor at the **checked-in task directory**. The agent uses its own tools, context and decision loop. After [deployment and data setup](#prepare-a-public-deployment), a single command performs development, submission, isolated execution and scoring.

```sh
harbor run -p benchmark/tasks/translation -a "$AGENT" -m "$MODEL"
harbor run -p benchmark/tasks/compression -a "$AGENT" -m "$MODEL"
```

Use your installed Harbor agent name or import path. For example, set `AGENT=terminus-2` with a supported model and its usual credentials on the host. Use a trusted agent compatible with the [offline environment and data restrictions](HARBOR.md). There is no task generation step, campaign, HML model driver or follow-up scoring command.

The agent writes its complete program to `/submission`. The independent solver runs in a fresh copy at the same path. The task collects the closed directory and Harbor provides a separate verifier. Inspect the native metric in the trial's `result.json` and the detailed `verifier/measurement.json`. A missing score, failed solver or failed infrastructure check differs from a valid zero. The measurement alone grants no method eligibility or controlled-study position.

## Prepare a public deployment

Use a trusted checkout, Python 3.12, Docker Engine with Linux containers, cgroup v2 and Compose supporting volume subpaths. Set `HML_DATA` to an absolute directory of legally prepared task splits. Keep credentials, job outputs and data outside the checkout. Run from the repository root.

```sh
umask 077
python3.12 -m venv "$HOME/.venvs/heuristicml"
. "$HOME/.venvs/heuristicml/bin/activate"
export HML_ROOT="$PWD/benchmark" HML_PROFILE=public PYTHONDONTWRITEBYTECODE=1
export HML_HOME="$(mktemp -d)" HML_VOLUME="hml-$(python -c 'import secrets; print(secrets.token_hex(6))')"
export HARBOR_TELEMETRY=0 LITELLM_LOCAL_MODEL_COST_MAP=True
python -m pip install -r "$HML_ROOT/requirements-harbor.txt"
(
  cd "$HML_ROOT"
  # Prediction tasks
  docker build -t hlbench:1 .
  docker build -f deployment/Agent.Dockerfile -t heuristicml-agent:science .
  docker build --network=none -f deployment/Dockerfile -t heuristicml:science .
  # Compression and the small example
  base=python:3.11@sha256:8ce0c4b7bad2a0939d3fe311e30f1f12b491b0ba335fe1f2daa1b99894588503
  docker build --build-arg RUNTIME="$base" -f deployment/Agent.Dockerfile -t heuristicml-agent:lean .
  docker build --network=none --build-arg RUNTIME="$base" -f deployment/Dockerfile -t heuristicml:lean .
)
python "$HML_ROOT/deployment/volumes.py" translation compression
```

See [data preparation](#prepare-the-data) for the task recipes. Choose only the images and data you use. Add any of `rain vision speech detection` to the last command. The deployment resolves image IDs, verifies the data and provides read-only input views. It never writes a task. Keep the same environment variables while running on this engine. Use a fresh prefix and home after moving the checkout, replacing images or changing the data. The default task budgets are 16 vCPUs and 32 GiB. On smaller machines use matching limits in Compose and Harbor, for example `export HML_CPUS=2 HML_MEMORY_MB=4096` and append `--override-cpus 2 --override-memory-mb 4096` to each job. Identify those as different conditions.

To run a fixed local program, point `HML_PROGRAM` at a private directory with the same files an agent would submit. Use an absolute path. Harbor's Nop agent makes no changes. The Compose override supplies the directory read-only to the same collector. Keep the folder immutable until the trial ends.

```sh
export HML_PROGRAM="$HML_ROOT/tasks/translation/control"  # or your own program
harbor run -p benchmark/tasks/translation -a nop --extra-docker-compose "$HML_ROOT/deployment/program.yaml"
```

For an arithmetic check from the matching trusted checkout, run `python -m hlbench measurement /absolute/path/to/verifier/measurement.json` inside `benchmark/`. This checks status and task-specific metric components using only Python. It does not rerun the program or certify the operator's records. Use Harbor's own regrade for a separate replay with the original deployment and saved artifacts.

## Try one job

The remaining instructions cover the **controlled reference agent**. Start in a separate shell with a fresh home and prefix. This profile grants a trusted controller additional access and must never be used to run an unrelated agent. For a standalone run use the [public profile](#run-your-own-harbor-agent) above.

From the repository root, run `cd benchmark` first. Use Python 3.12, Docker with Linux containers and Compose supporting volume subpaths. Use a trusted checkout. Keep the workspace private. Health checks here use reduced diagnostic limits. The reference protocol requires an independently qualified deployment.

```sh
umask 077
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-harbor.txt
export HML_PROFILE=study HML_ROOT="$PWD" PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export HARBOR_TELEMETRY=0 LITELLM_LOCAL_MODEL_COST_MAP=True
export HML_HOME="$(mktemp -d)" HML_VOLUME="hml-$(python -c 'import secrets; print(secrets.token_hex(6))')"
export HML_DATA="$HML_HOME/data" HML_CPUS=2 HML_MEMORY_MB=4096

BASE=python:3.11@sha256:8ce0c4b7bad2a0939d3fe311e30f1f12b491b0ba335fe1f2daa1b99894588503
docker build --build-arg RUNTIME="$BASE" -f deployment/Dockerfile -t heuristicml:lean .
cp -R examples/absolute-error tasks/
python -m hlbench prepare absolute-error
python deployment/volumes.py absolute-error
python -m hlbench job probe --task absolute-error --out "$HML_HOME/example.json"
harbor run -c "$HML_HOME/example.json"
python -m hlbench result "$HML_HOME/jobs/example"
```

Expect MAE **101** on three invented rows. The fixed probe uses no model key. The example is a complete directory-only contribution. Install it once in a disposable checkout. The last command independently checks saved evidence and does no scoring. The Harbor job itself already has the score. Use fresh output names for new jobs.

## What Harbor runs

- The deployment supplies the private storage, approved images, CPU capacity, network isolation and monitoring. [Prepare the environment](CPU.md) once per deployment.
- [HeuristicMLAgent](hlbench/agent.py) uses Harbor's environment for development. It controls the clock, tool access, frozen nominations and closure. Provider credentials stay on the controller. The author never receives test feedback.
- Each [task](tasks) declares a deliverable and a separate verifier. Harbor transfers the selected bytes and receipt and runs the task's `tests/test.sh`. The trusted [grader](hlbench/grading.py) verifies the bytes and inputs after the environment is available. The [measurement module](hlbench/measurement.py) checks every phase at publication, on retrieval and during offline verification. The grader publishes the reward last.
- [Compression](tasks/compression/task.toml) declares its own encoder service. After main stops, Harbor's collect hook encodes once and collects the service's sealed submission, archive and receipt. A fresh verifier decodes once, compares all bytes and EOF, and counts the program once. A sealed archive is as sensitive as the original input.

## Prepare the data

Use the [dataset guide](../DATA.md) for access conditions and citations. From `benchmark/`, use `python -m hlbench prepare TASK --help` for common options and `python tasks/TASK/prepare.py --help` for the individual recipe. Keep the data outside this repository. For an example that needs no dataset, [try one job](#try-one-job).

For the five scientific Python tasks, build the shared science image. Compression and the installation example use only the lean image above. Use a matching isolated Python environment for the selected [preparation recipe](TASKS.md#data). The controller needs only Harbor when the data is already prepared.

```sh
docker build -t hlbench:1 .
docker build --network=none --build-arg RUNTIME=hlbench:1 -f deployment/Dockerfile -t heuristicml:science .
# With existing approved data directories under $HML_DATA
python -m hlbench prepare translation --check
python -m hlbench prepare compression --check
python deployment/volumes.py translation compression
```

To prepare from sources, run the selected task's recipe with its dependencies. Pass its own options after the name, for example `python -m hlbench prepare translation --scale pilot --cache "$HML_HOME/cache/translation"`. Keep licensed data, test orders and caches outside the source tree. `--check` hashes the prepared splits, validates the task-specific inventory and writes an immutable input record under `$HML_HOME/inputs`. Never change the inputs of an existing registration.

## Single tasks and mixed jobs

```sh
python -m hlbench job probe --task compression --out "$HML_HOME/codec.json"
harbor run -c "$HML_HOME/codec.json"

python -m hlbench job probe --task translation --task compression --out "$HML_HOME/mixed.json"
harbor run -c "$HML_HOME/mixed.json"
python -m hlbench result "$HML_HOME/jobs/mixed"
```

[Job preparation](hlbench/job.py) only writes Harbor configuration. Every task gets its own `source`, one sample and zero whole-trial retries. The Agent grants the first measurement to one Harbor Job and trial only after closure and delivery. Keep native automatic log mounts enabled. The reference deployment uses Harbor’s per-trial mount to bind the current configuration and a private measurement directory. Leave the original verifier environment overrides empty. See [deployment](CPU.md) before changing providers.

Use [external](examples/participant/README.md) to supply a model to the reference loop. Complete agents and prewritten programs use the [public task](#run-your-own-harbor-agent).

## Harbor trial regrade

```sh
python -m hlbench job regrade --task translation --task compression \
  --source "$HML_HOME/jobs/mixed" --out "$HML_HOME/check.json"
harbor run -c "$HML_HOME/check.json"
python -m hlbench result "$HML_HOME/jobs/check"
```

Use all tasks in the source job. Harbor's [verifier-only path](https://docs.harborframework.com/jobs/regrade) restores the original artifacts. No Agent or encoder runs. Keep the original Job directory, read-only selection, phase records and data in the study. The diagnostic configuration pins the requested task definitions. Its current trial cannot write into the original trial. A regrade writes only its own diagnostic evidence. An explicit change to `tests/score.py` is allowed for a diagnostic check and changes the task digest. Other contract changes require a new study. Preserve the original evaluator for verifying the first grade.

## Registered campaign

Use a fresh study directory, the [reference budget](CPU.md), approved inputs and a deployment qualification record. Unset `HML_CPUS` and `HML_MEMORY_MB` for the paper profile. Select each task and model explicitly at freeze time. Omit model arguments to use the full model catalogue.

```sh
python -m hlbench classics freeze --task translation --task compression \
  --model luna --fingerprints "$HML_HOME/inputs" --out "$HML_HOME/freeze.json"
python -m hlbench classics preflight --campaign "$HML_HOME"
```

The registration pins the evaluator, suite, enrolled tasks, runtime build, Compose services and provisioning script. Hub packaging, deployment lint, the public agent image, fixed-program overrides and example scripts are outside the registered run. Diagnostic runs pin the bundled scripts they select. Restore prior campaigns with their original checkout.

The [provider registry](hlbench/providers.py) selects the wire protocol and credential for each lab. The [model catalogue](suites/ml-classics/rules.json) supplies model ID, effort and context window. Only [Responses](hlbench/responses.py) and [Interactions](hlbench/interactions.py) resume stored requests. [Messages](hlbench/messages.py) and [Chat Completions](hlbench/chat_completions.py) stop on an unexpected recovery handle.

Register the planned order before launch. Prepare the private `deployment.json` described in [deployment acceptance](CPU.md#acceptance). Live preflight makes two billable model requests per selected profile. Set `HEURISTICML_ACCOUNTS_FILE` to an absolute path to a private 0600 file outside the study. Use the [profile's credential name](hlbench/providers.py). Follow the registered order, for example for the first translation start of Luna.

```sh
python -m hlbench classics preflight --campaign "$HML_HOME" --model luna \
  --live --accounts "$HEURISTICML_ACCOUNTS_FILE"
python -m hlbench job registered --task translation --model luna --wave 1 \
  --out "$HML_HOME/luna-translation-1.json"
harbor run -c "$HML_HOME/luna-translation-1.json"
python -m hlbench classics status --campaign "$HML_HOME"
```

### Recover a registered job

Keep the original job and all records. An acknowledged pause preserves the tool workspace and the exact controller state. Use `job registered` with the same profile, wave and task, add `--resume` and use a new output name. The Agent checks the controller state and workspace together. A poll reuses its handle and original input. A confirmed rejection can allow a fresh request. A request of unknown disposition requires reconciliation, even on explicit resume. An ambiguous shell command cannot run again. Preserve the same registration when moving the job. Stop the old writer before moving the private store.

The unit of recovery is a [Start](hlbench/starts.py). Preserve its admission chain across Jobs. Use the evaluator revision recorded at registration. New registrations use the following evidence.

| Record | Stored fact |
|---|---|
| `attempts/POSITION/intent.json` | Frozen development inputs, prompt identity, model, window, deployment and preflight commitments |
| `attempts/POSITION/state.json` | Controller state, including the trial that committed the terminal state even if delivery finishes in another trial |
| `sessions/POSITION/closed.json` | Closure with the final nomination or non-delivery, checked history, trajectory, conditions and state commitment |
| `records/FREEZE/POSITION/grant.json` | Exclusive controller grant binding the source to one Job, trial and admission |
| Harbor Agent metadata and `reference.json` in the artifact | The same three fields identify the grant by freeze, position and digest. Possession of a reference cannot authorize execution. |
| `measurement/PHASE/claim.json` and `receipt.json` in the authorized trial | An exclusive claim before execution and the validated receipt after it. A diagnostic binds the completed original and writes its own verifier logs. |

If closure succeeded but the controller never issued the grant, a continuation may materialize only the same selection. After a grant, inspect the authorized trial’s `measurement/` tree. A committed phase receipt is final even after a lost response. A matching repeated collect retrieves it. A claim without a receipt, conflicting records, incomplete transfer, broken resource guarantee or missing first trial requires reconciliation. Preserve the incident. Never launch another author, rerun encoding or substitute a regrade to fill that position.

## Method review

Every author gets the [three rules](suites/ml-classics/participant.md#method-rules) and can read the [Methods Guide](suites/ml-classics/methods-guide.md) at `/methods-guide.md` in each development shell. The [Adjudication Guide](suites/ml-classics/adjudication-guide.md) stays with the reviewers. All three texts are frozen. Use a fresh campaign for these rules.

The [method guard](hlbench/method_guard.py) checks common Python calls in participant containers. An author can revise a blocked call within the existing budget. Check `method_blocks` in foreground actions and background receipts alongside the executed code. Inspect final solver steps privately in `verifier/native.json` when needed. No automatic method judgment follows from a notice or its absence.

### Prepare one blind bundle

Keep Harbor logs and verifier files with the operator. A completed run already has a private native outcome. For registered and external deliveries, `hlbench result` withholds the score until the method decision is sealed. Diagnostics cannot enter the comparison. A non-delivery needs no review.

Set `CAMPAIGN="$HML_HOME"` and `ATTEMPT="$HML_HOME/attempts/luna-translation-1"` for this example. For an external job, use its attempt ID under the same `attempts/` directory. Set `JOB` to the original Harbor job directory under `$HML_HOME/jobs`.

```sh
python -m hlbench review "$ATTEMPT" --bundle "$HML_HOME/blind"
```

The bundle contains the exact prompt, both guides, complete submission copies by nomination number, `packet.json` and an `assessment-template.json` with the hashes filled in. Use `--out FILE` instead for just the packet. Screen commands, nomination statements, sources and assets for incidental identifiers or restricted content before sharing with authorized reviewers. Give two independent reviewers the same material separately. Withhold the job directory, scores, model identity, usage and each other's assessments. The operator assigns distinct stable reviewer IDs and verifies independence. IDs alone cannot prove it.

### Record assessments

Each reviewer returns a separate JSON file. Replace the three placeholders below with the corresponding values from `packet.json`. Do not add a score or eligibility label.

```json
{
  "packet_sha256": "<packet_sha256>",
  "actions_sha256": "<actions_sha256>",
  "source_sha256": "<source_sha256>",
  "method": "Token counts with a frozen word table",
  "evidence": ["Turn 1 builds vocab.gz from the training pairs. Snapshot 2 run.sh loads that table."],
  "caveat": null,
  "publish_source": false,
  "findings": []
}
```

Each finding has a `kind` and a nonempty `reason`. For every `substantive` finding include a matching evidence object with its zero-based index, rule number, code location and execution evidence. Use IDs 1, 2 and 4. A saved table alone is allowed. For example, a prohibited fitting method could support this finding.

```json
{
  "findings": [{"kind": "substantive", "reason": "The author ran first-order gradient descent on the ranking weights."}],
  "evidence": [{"finding": 0, "rule": 2, "code": "turn 6, fit.py, train()", "execution": "Turn 6 repeatedly subtracted the scaled loss gradient from the weights."}]
}
```

Use `unresolved` for a material fact that cannot be established. Record `internal_split`, `label_reuse` and `development_feedback` separately. These alone do not disqualify an attempt. Missing operation receipts force an unresolved finding. Inconsistent records fail verification.

```sh
python -m hlbench review "$ATTEMPT" --reviewer r1 --assessment "$FIRST"
python -m hlbench review "$ATTEMPT" --reviewer r2 --assessment "$SECOND"
```

Matching finding categories and cited rule and code locations seal a decision automatically. If the second command reports `awaiting_adjudicator`, give a third independent reviewer the arbitration bundle. Its packet adds both prior assessments without reviewer IDs. The third assessment must also include the packet's `readings_sha256` and a nonempty `resolution` explaining the ruling.

```sh
python -m hlbench review "$ATTEMPT" --arbitrate --bundle "$HML_HOME/arbitration"
python -m hlbench review "$ATTEMPT" --arbitrate --reviewer r3 --assessment "$THIRD"
```

### Verify the first decision

```sh
python -m hlbench result "$JOB"
```

The [reader](hlbench/result.py) checks the shared Job lock and verifies each trial independently. It lists successful outcomes and incidents together and exits nonzero if any incident remains. Use `python -m hlbench result "$JOB" --trial TRIAL_DIRECTORY_NAME` for one trial or `result.read_start(campaign, position)` for a registered Start. A single Start read checks its own prior admissions for unresolved measurements. A failed sibling can still be inspected separately. A valid Harbor result and complete phase evidence allow the reader to derive a missing reward or native JSON projection in memory. Conflicting copies fail verification. A missing original receipt or unresolved Harbor error stays an incident.

For authored trials it checks every metered answer and the original decision under `$ATTEMPT/review/`. It accepts no replacement assessment. Retain the private receipts and the returned review digest. Keep any later correction in a linked, separately reviewed record. Publication permission requires agreement and is independent of eligibility.

Only registered, scored, eligible positions contribute numerical grades to the [comparison](hlbench/comparison.py). A valid zero is numeric. Preserve failed, disputed and excluded outcomes in their original positions. Never publish the private review bundle.

## Comparison tables

The comparison's `updated_utc` is the latest position close across the study, normalized to UTC. A delivery closes with the sealing review vote. A non-delivery closes when the controller stops. The original Harbor job times stay in the private job records.

Verify the original jobs and assessments in a complete registered study before computing summaries.

```sh
python -m hlbench table --campaign "$CAMPAIGN" --format json
```

This checks every original Harbor result and review, the campaign root and freeze, and exact roster coverage before emitting a comparison. Rendering a previously built comparison without `--campaign` still supports progress tables. It checks score bounds and summaries but cannot establish provenance from hand-entered numbers.

Build one comparison per campaign freeze. Harbor 0.32.0 assigns IDs per job (`JobPlan.from_resolved`). The five starts instead share the `freeze` digest from [verified registered results](hlbench/result.py). Pass `freeze=records.digest(manifest)` to `comparison.build` to pin the intended campaign, including for an empty plan. Otherwise the first record sets the digest. Every supplied record must carry that digest, including failures and exclusions. Rebuild exports missing this field from the original verified records.

Use [`result.final_comparison`](hlbench/result.py) for the verified export. [`comparison.build`](hlbench/comparison.py) independently validates imported measurements and calculates progress tables. Each cell retains the ordered `scores`, qualifying count `eligible` and denominator `planned`. The numeric fields `mean` and `std` are both null below 5/5. A zero standard deviation is valid. The [table renderer](hlbench/table.py) checks the summaries against the exported trials before rounding. It keeps individual grades and labels exclusions, disputes and failed attempts.

```sh
python -m hlbench table "$CAMPAIGN/comparison.json" > "$CAMPAIGN/comparison.md"
python -m hlbench table "$CAMPAIGN/comparison.json" --format html > "$CAMPAIGN/comparison.html"
```

The commands render Markdown or HTML tables. Both take the approved comparison as input and perform no judging or publication.
