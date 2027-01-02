# Contribute a task

Start with [absolute-error](examples/absolute-error). Copy it once to `tasks/<id>/`. Replace the ID in the package name and volume references. Set the package version independently. The folder name, Harbor short name and job source must match. Store runtime inputs, archives, trial IDs and results outside the task.

## What belongs in the directory

| File | Responsibility |
|---|---|
| `task.toml` | Harbor name, version, images, limits, one service-owned artifact, its collect hook and a separate verifier. Set `metadata.heuristicml` metric, direction, unit, positive integer n and distinct entrypoints. Ordinary prediction uses one entry point. Tasks with a collection phase may declare multiple entry points. Optional minimum, maximum and digits describe a native score. |
| `instruction.md` | Objective, input and prediction formats, test instance, allowed information and submission entry points. The Agent adds [common instructions](suites/ml-classics/participant.md) and the optional `environment/runtime.txt`. |
| `environment/docker-compose.yaml` | Inherit the public or study author and trusted collector roles. Declare task-owned services here when needed. |
| `prepare.py` | Produce splits and a manifest under `--root`. A task that distributes approved prepared data can use only `prepare --check`. |
| `tests/docker-compose.yaml` and `tests/test.sh` | Supply the verifier view. For ordinary prediction use the shared prediction role and `exec python -m hlbench.grading`. |
| `tests/score.py` | Read `--root` and `--pred`, write `metrics.json` and `examples.json` under `--out`. Use [InvalidPredictionError](hlbench/prediction.py) inside `scoring()` only for participant errors. |
| `tests/audit.py` | `check_data(root, manifest, files)` verifies the cohort and returns expected paths excluding manifest.json. `check_grade(metrics)` recomputes the native score from auditable components. Use `valid_predictions(phase, files)` to check the relative paths in the output digest map. For one intermediate phase, declare `PREDECESSOR` in this file. Supply `check_artifact(directory, receipt)`, `transfer(directory, destination)` for successful outputs and `check_evidence(delivery, predecessor, grade)` for task-specific cross-checks. |
| `control/` | A deterministic, key-free text program for the probe. It never enters a model workspace. |
| `review.md` | Optional task-specific instructions for blind reviewers. Never include reference answers or author identity. |

The public and study profiles use the same source directory. Keep the final `## Harbor submission` section of the example visible to ordinary agents. The reference harness supplies its own nomination instructions in place of that final section. Test the original directory with an unmodified agent and verify that the agent develops a program, checks development output and delivers the required files. A fixed control or provider adapter cannot demonstrate this.

The shared [submission checks](hlbench/submission.py) handle file safety, bytes and executable bits. The [measurement module](hlbench/measurement.py) resolves the original predecessor, checks both its private and transferred copies and binds the next claim to the checked receipt. The [grader](hlbench/grading.py) provides `Grade(delivery, collection=True).collect(execute, destination)` for the sidecar. In the separate verifier, `grade.prior` exposes the checked receipt and `grade.finish(execute)` propagates a failed predecessor without invoking the solver. Diagnostics never call the sidecar. Keep scoring and unusual execution inside the task. For a working two-step example see [compression](tasks/compression/tests/codec.py). Its service has a read-only delivery volume and its own Harbor artifact. No dispatch table or host verifier is needed.

## Data

Use private directories for `train/`, `dev/`, `test/`, `private/` and `manifest.json`. Empty split directories are allowed. Train, dev and the authorized solver inputs must be readable by unprivileged processes at their mount locations. Keep the parent private. Set task-specific filtering under `metadata.heuristicml.feedback` where required. Compare the [text policy](tasks/translation/task.toml) and [image policy](tasks/vision/task.toml).

Run `python -m hlbench prepare <id>` with the recipe options. The command supplies `--root` and requires both a new `$HML_DATA/<id>` and a new `$HML_HOME/inputs/<id>.json`. It runs the recipe in a private directory on the data filesystem, verifies the inventory and publishes the directory before creating the immutable input record. Use independent files for each split. Hard links, symbolic links and special files fail verification.

Use `prepare <id> --check` without recipe options for existing approved inputs, including recovery after the directory was published but the record was lost. It leaves the data untouched, creates a missing record or checks the existing one. A different dataset or task definition needs a new registration. Preserve the old study and data.

The task's `check_data` receives a read-only mapping of relative paths to SHA-256 digests. To hash a sequence in a specific order, call `files.hash_into(path, aggregate)` before reading that file's digest. One pass updates the supplied hash object and computes the individual digest. Each fingerprint independently checks the entire inventory, including files the task never opened.

Review the task, recipe, image and mounts before preparing or launching it. Discovery reads declarations only. Preparation and offline verification execute the selected trusted audit code. A task can provide its own runtime image using the same isolated shell layout and method guard. Install preparation dependencies in an isolated environment or use the reference science image. Keep restricted inputs in approved storage.

For ML Classics, pass `--scale pilot` and the task's own cache. See the selected recipe for source and license requirements. Vision fixes train and dev and needs fresh private test orders. Detection rejects development scorers. Speech checks the waveform sequence and grouping. Rain uses the 256-event cohort. The compression scorer counts every submitted byte once.

## Acceptance

Run `python deployment/check.py tasks/<id>` to check both Compose roles and the permitted trial mounts. Run [the installation check](README.md#try-one-job) with the new ID. Check a known result, valid zero if defined, malformed prediction, missing reference and a mismatched receipt. Test both original verification and a native regrade. Check the new task alone, in a mixed job, and from a relocated copy. Inspect a blind packet and checked comparison. Remove the task and compare independent package digests. See [the executable contribution test](tests/portability.py).

Selecting a task for a study changes that registration. Publishing a dataset uses a separate [explicit selection](HUB.md). Neither requires a shared task catalogue edit. Change the common protocol only when the contribution needs an unsupported capability.
