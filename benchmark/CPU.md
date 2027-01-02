# Deployment and resource evidence

A deployment provides Linux environments, reserved capacity, data access, private durable storage and incident monitoring. Harbor starts and stops the environments, applies supported limits, runs commands and transfers artifacts. [The protocol](suites/ml-classics/METHODS.md) sets the budget.

## Public and controlled deployments

Use [the public setup](README.md#prepare-a-public-deployment) for stock Harbor agents. `HML_PROFILE` defaults to `public`. The public home contains only input fingerprints and pinned image descriptors. The author sees neither that home nor the repository. The verifier has a read-only view of the task, scoring code, inputs and input fingerprints. The public deployment needs no Jobs tree, provider preflight, controller history or votes. Docker-specific mounts stay in Compose. Use `--image heuristicml-agent:science=LOCAL_IMAGE` or `--image heuristicml-agent:lean=LOCAL_IMAGE` for a compatible development image. The solver stays pinned separately.

## Reference setup

For the following study procedures, set `HML_PROFILE=study` in a separate shell with a new prefix. Use the same profile for preparation, launch, recovery and regrade.

Use the [quickstart](README.md#try-one-job) with Docker Engine, Compose v2.35 or newer supporting volume subpaths, Linux cgroup v2 and the native Docker provider. Run the controller next to the engine. The Docker build creates two unprivileged filesystem roots with a shared immutable toolchain. Image assembly is independent of the task data. The base interpreter inside the submitted program is Python 3.11. Harbor itself uses Python 3.12 on the controller. Rebuild the images after changing the method guard.

| Input | Meaning |
|---|---|
| `HML_ROOT` | Absolute benchmark directory containing the shared [role definitions](deployment/compose.yaml) |
| `HML_HOME` | Private study root with attempts, sessions, input commitments, records and Harbor jobs |
| `HML_DATA` | Private parent of the prepared splits by task ID |
| `HML_VOLUME` | Unique volume prefix for this deployment and study |
| `HML_CPUS`, `HML_MEMORY_MB` | Optional diagnostic limits. The job and Compose must see the same values. The prompt states the checked limits without promising a reservation. |

[volumes.py](deployment/volumes.py) provisions operator-owned local named volumes and resolves the task image tags to immutable Docker IDs under `images/PREFIX/`. Compose uses these IDs on the author, collection and verifier roles. Supply `--image TASK_TAG=LOCAL_IMAGE` when a local image uses a different tag. Use the same runtime for the roles of one task. Roles of different tasks may use different images. Choose a new prefix after moving the store. A registered continuation must still match its approved image. A cross-architecture diagnostic on a control records its own image ID. A different storage system can supply the same names and relative directories. Restrict access to this engine and storage. Never share the Docker socket, a directory with credentials or a writable source checkout with a guest. Stop all writers before moving a study. Give the new deployment a fresh volume prefix. Retire created volumes only after verifying the destination and retaining the evidence.

- `PREFIX-code` contains the installed benchmark. Mount only the shared Python package and suite read-only.
- `PREFIX-TASK-definition` and `PREFIX-TASK-inputs` each contain one approved tree. The author mounts train and dev. A prediction solver also gets test. Only trusted processes have access to private references.
- `PREFIX-study` supplies sessions to the author. The trusted verifier and collection service see records and Jobs read-only. From Harbor’s automatic verifier log path, Compose binds that trial’s `config.json` read-only and only its sibling `measurement/` for writing original claims. The deployment check inspects both host paths and their access modes. Regrade has a different trial directory and writes diagnostic evidence in its own verifier logs. None of these mounts are visible to participant processes. The private stores require atomic rename, hard links, reliable exclusive creation and fsync. The controller and trusted roles see the same files. Each active author has an independent process lifetime lock. The unprivileged shells have no path to either store.
- Every task has a private submission volume. Compression uses its encoder as the collector. The main service holds its lifetime lock. On release, the collection hook checks that the Agent closed and the exact selected bytes are present. The verifier receives the sealed bytes from Harbor and runs the decoder in a new environment. Include the waiting encoder in capacity estimates.

The [Linux deployment](hlbench/linux.py) resolves the runtime pin, verifies that the trial binds refer to the original files, and handles solver ownership and scorer accounting. The reference profile uses Compose `network_mode: none`, zero swap, no new privileges and a PID ceiling. The command implementation uses distinct UIDs and filesystem roots, a cleared environment, a bounded output tail and UID-wide cleanup. The controller and grader run outside those roots. The shared memory limit includes the runtime. Each unprivileged root has a separate 512 MiB tmpfs for POSIX shared memory. Pages count against the same memory limit. Thread defaults follow the CPU ceiling rounded down to at least one. Each command gets fresh temporary and shared memory space. Admission exercises both interpreters and their automatic method hooks as the participant UIDs. Guest filesystems omit host process information. This setup has been tested with cooperative research programs. A public hostile-code service needs a separately qualified isolation policy.

## Acceptance

For every paper attempt reserve and cap 16 logical CPUs and 32 GiB across foreground and background work. Require zero swap, offline access and zero GPUs. Apply the same limits to each independent entry point and trusted scoring phase. The default Docker policy enforces limits. The deployment provides the reservation and reports effective conditions under load. The in-environment checks reject wrong limits for registered starts and record the observed CPU and memory ceilings, swap, interfaces, GPU count and method guard.

Before authoring, supply `$HML_HOME/deployment.json` with the following fields. Store the supporting evidence alongside it under access controls. A profile is an operator attestation. The evaluator cannot infer a reservation, physical isolation, scientific equivalence or an image's actual provenance from the quota.

| Field | Required contents |
|---|---|
| `freeze` | The digest printed by `classics freeze` |
| `budget` | Output of `python -c 'import json,hlbench.resources as r;print(json.dumps(r.budget()))'` |
| `images` | Enrolled task IDs mapped to the approved immutable image IDs including the `sha256:` prefix |
| `hardware`, `placement`, `capacity` | CPU model, topology, virtualization, assignment, reservation and the tested concurrency including idle sidecars |
| `network`, `storage`, `monitoring` | Verified isolation, transfer capacity, sensitive artifact retention and incident evidence references |
| `calibration` | Matched workload measurements at idle and target concurrency, with the acceptance decision |

Record image resolution for every role, effective allocation, storage throughput, OOM and cancellation evidence and deviations. Keep billing separate. A verified participant timeout or OOM is terminal. Missing guarantees, uncertain execution or conflicting evidence require reconciliation. A fresh invocation never resets an existing claim.

## Qualifying another deployment

Supply the same filesystem views, runtime and guarantees through its native Harbor provider. Test service-owned collection, idle service capacity, teardown, separate verification, mode restoration, sync and private transfer. Run the same controls, compare the locked task digests and check the native measurements and evidence. The checked Docker deployments cover ARM64 and x86-64. A managed provider must separately demonstrate the required Compose, storage and isolation capabilities.
