# Verify the evaluator

## Live acceptance

Use an isolated deployment with authorized data and a trusted model endpoint. Follow the [public setup](README.md#prepare-a-public-deployment). Work from the repository root with clean task directories. A script or prewritten solution cannot establish agent support.

```sh
harbor run -p benchmark/tasks/translation -a "$AGENT" -m "$MODEL" --job-name test-translation
harbor run -p benchmark/tasks/compression -a "$AGENT" -m "$MODEL" --job-name test-compression
for task in detection rain speech vision; do
    harbor run -p "benchmark/tasks/$task" -a "$AGENT" -m "$MODEL" --job-name "test-$task"
done
```

Use separate jobs for different metrics. Keep normal agent configuration, an empty workspace and no control program. Record the agent version, tool trajectory, actual instructions, image IDs, task lock and development check. Confirm the agent wrote the entry points and that only the closed program crossed the handoff. Inspect each trial's own exception state and reward validity. A successful shell exit of Harbor alone is insufficient. A missing grade, setup failure, privacy block or invalid output is an unsuccessful positive control. Retain these attempts.

Require `verifier_environment_mode=separate`, an independently scored receipt, the expected metric and denominator, and exact agreement of the reported native value with the scalar in Harbor's trial result. Verify with the matching trusted checkout, for example from the repository root:

```sh
record=$(find "$PWD/jobs/test-translation" -path '*/verifier/measurement.json' -print -quit)
(cd benchmark && python3.12 -B -m hlbench measurement "$record")
```

This command checks the stored execution status and metric arithmetic. It does not require Docker, Harbor or study credentials. It cannot establish the correctness of the original predictions, the method or study inclusion. For a codec also check distinct phase hosts, archive integrity, reconstruction through EOF and full program accounting. Retain the original archive privately for a decode-only Harbor regrade.

## Fixed programs and fault controls

After the same deployment setup, select a source tree through Harbor's Compose override. The override applies only to the author environment. No model is used.

```sh
export HML_PROGRAM="$PWD/benchmark/tasks/translation/control"
harbor run -a nop -p benchmark/tasks/translation --extra-docker-compose "$HML_ROOT/deployment/program.yaml"
```

Compare source, prediction and full metric digests with the reference controls. A deployment lacking capacity evidence may describe this control but cannot qualify as a matched research run. Keep the data-loss controls and incident records required by [the agent guide](HARBOR.md).

## Offline and controlled tests

Run the commands below from `benchmark/` using the activated Harbor environment. They use no paid provider. For reference studies set `HML_PROFILE=study` and use a new home and volume prefix.

```sh
python -B -m unittest discover -s tests
python deployment/check.py tasks/* examples/absolute-error
python -m hlbench hub --task translation --task compression --out "$HML_HOME/local-dataset"
python -m hlbench hub --task translation --task compression --check "$HML_HOME/local-dataset"
```

[The deployment check](deployment/check.py) supplies Harbor’s lint image placeholder and runs Harbor lint. It replaces the two generic external and writable bind warnings with exact path, role and access checks on the normalized Compose model. Plain `harbor lint` alone cannot resolve the deployment’s image inventory. Only run this on reviewed packages. The tests cover public delivery, method status, score arithmetic, tool authority, generation receipts, admission, compaction and recovery, review panels, independent measurement checks, executable flags and comparison statistics. The contribution check installs a new task and changes discovery after registration. It also tests exclusion, incomplete coverage, a valid zero and MAE above 100.

## Harbor native integration

Use the lean image for the contribution test. It creates a temporary copy under the supplied new directory, adds a task without changing the evaluator, runs it, removes compression, relocates a mixed job, regrades it and checks for mismatched evidence. It also hides the original grade and tries both a normal regrade and a copied verifier override. Changing only the guest rules must stop the author before its clock starts and a changed delivery before any trusted score. An optional data parent adds the real codec under a different name, a partial mixed Job, a nested `author.lock` and a corrupt archive control.

```sh
python -B tests/portability.py --out "$HML_HOME/../independent-check"
# With approved $HML_DATA/compression in a separate private location
python -B tests/portability.py --out "$HML_HOME/../independent-codec" --data "$HML_DATA"
```

Use absolute scratch paths outside the checkout. To provision a separately installed lean runtime, pass `--image heuristicml:lean=LOCAL_IMAGE` to the contribution test. The same pin applies to its drift controls. Keep the resulting JSON and logs for investigation. A corrupted archive must fail before a diagnostic claim. A changed source must invalidate the saved result.

For the full set, [prepare](README.md#prepare-the-data) each pilot root and provision its volumes. Repeat `--task` for the six IDs. Run the generated configuration and then run the native [diagnostic regrade](README.md#harbor-trial-regrade). Compare full metrics, prediction hashes, program digests, task locks, origin trial IDs and the distinct source groups. The diagnostic has no Agent execution. For compression compare the sealed archive digest and verify that the original encode and grade receipts did not change.

## Commands and failure attribution

With translation prepared, run the following key-free jobs.

```sh
python -m hlbench job probe --task translation --case background --out "$HML_HOME/overlap.json"
harbor run -c "$HML_HOME/overlap.json"
python -m hlbench result "$HML_HOME/jobs/overlap"

export PYTHONPATH="$HML_ROOT:$HML_ROOT/tests"
python -m hlbench job external --task translation --model tool-check --effort none \
  --driver shell_checks:driver --out "$HML_HOME/shell.json"
harbor run -c "$HML_HOME/shell.json"
python -m hlbench result "$HML_HOME/jobs/shell"
```

The overlap probe checks a snapshot surviving foreground edits, context compaction, read-only completed output, and cancellation at finish. The shell driver checks C++ compilation, method interception, an allowed joint Newton fit, visibility, bounded feedback and a timed-out descendant. The external author result stays pending review. Use `--case restore` for the six-action translation control.

A probe with `--case error` must retain `solver_error`. Use `--case invalid` to check malformed output and `--case refused` to check non-delivery. Each has an empty reward. A valid zero has a numeric reward. Missing inputs, reference errors, failed cleanup, changed selections and uncertain phase claims must stop without a valid score. Inspect the original logs, claims and deployment events. Never infer success from the top-level CLI exit status alone.

## Check a registered study

Run `python -m hlbench table --campaign "$HML_HOME" --format json` from `benchmark/` with a completed study. Each original start, including interruptions and exclusions, must be accounted for. See [deployment acceptance](CPU.md#acceptance) for the additional checks required before comparing agents.
