# Can Harbor preserve the ML Classics setup?

**Yes, with a local job that delegates development and judging to ML Classics.** This preserves the frozen interfaces while adding a Harbor lifecycle and output record. It provides no evidence that replacing the author loop, computer or agent yields equivalent model performance. The [runbook](README.md) and [local parity checks](parity.py) cover the supported invocation.

The release includes this adapter as an optional local integration. Its diagnostics run separately from the scored model campaign.

## What counts as support

| Claim | Scope | Evidence and remaining limits |
|---|---|---|
| Native task packages | Six single-step Harbor tasks | Harbor 0.32.0 parses all six, `harbor lint` passes, and each instruction equals the frozen prompt after Harbor loads it. The two-segment demo has a separate synthetic prompt. |
| Native run | Local `harbor run -c job.json` | Uses the published environment, agent, artifact and verifier APIs. Requires the generated job plugins, trusted checkout, local Docker and operator-held inputs. The task directories alone cannot grade. |
| Original author controller | Local `hlbench.classics run` under Harbor | The command owns the clock, original model-specific transports, reservations, recovery and nominations. A Harbor Job test used the real controller in process with an in-memory account and scripted provider. Live APIs, billing, a full three-hour wait and remote operation were not tested. |
| External author | A trusted factory implements the existing JSON Lines interface | A fixed callback ran through Harbor on IWSLT14. It runs the common controller loop. Provider identity, cost declarations, context handling and outages are external variables. This adapter enables only zero-cost replies on this path. |
| Arbitrary installed Harbor agent | Outside this protocol | An installed CLI can see or change different files and tools, add prompts, use persistent processes or expose raw data. A changed author could submit independently frozen source for a separately labelled comparison of delivered programs. That would require the same judge, dataset, resources and review evidence. |
| Replay only | A trusted selection digest and receipt bind a previously nominated tree | Tested on IWSLT14. It checks independent reconstruction and grading. It makes no claim about development success, time, cost or compliance of discarded work. |
| Trace compatibility | Native controller records plus a compact Harbor summary | No ATIF conversion or Harbor trajectory resume. A format conversion alone cannot establish what the model saw or reproduce tool effects, billing, nomination or grading. |

### Why custom plugins

The [maintained SWE-bench converter](https://github.com/harbor-framework/adapters/blob/0f0803c0f445985aaae4666349be33a93f204343/src/swebench/src/swebench_adapter/adapter.py) informed the task-directory generator. [Harbor's external agent](https://docs.harborframework.com/agents/custom-agents) and [custom sandbox](https://docs.harborframework.com/sandboxes/custom-sandboxes) keep the controller outside the participant process. The [separate verifier](https://docs.harborframework.com/tasks/separate-verifier) gives a clean second lifecycle and transfers artifacts. One container running both an arbitrary submission and a private scorer would still expose the references.

[Custom verifier support](https://docs.harborframework.com/jobs/custom-verifiers) permits an operator-side verifier to return a `VerifierResult` directly. This allows the original evaluator to keep solver and scorer mounts separate. Harbor's task loader still checks for `tests/test.sh`. That file exits with an error if the operator omits the plugins. It never launches the source or grants a socket. Revisit this choice if a portable provider can enforce the same staged mounts, accounting, immutable selection and receipt checks. Check plugin contracts against the [pinned release](https://pypi.org/project/harbor/0.32.0/) before upgrading.

## Protocol mapping

| Boundary | Enforcement and evidence |
|---|---|
| Frozen identity | [Generator](adapter.py) checks every file in `classics.identity()`, the six prompt hashes, tool definitions, rules and metric denominators against [freeze.json](../../suites/ml-classics/freeze.json). The adapter and external bridge are separately hashed in the job plan. The plan and task file inventories are rechecked at each environment start. These are integrity checks under a trusted operator. |
| Author information | [protocol.py](../../hlbench/protocol.py) composes the participant rules, package information, task and boundary. One of `shell`, `nominate`, `restore`, `finish` is allowed per generation. Extra instruction text, generic exec, host uploads and arbitrary downloads are rejected. Harbor sees a selection receipt after development. It never supplies the author with grades. |
| Development | [classics.py](../../hlbench/classics.py) and [workspace.py](../../hlbench/workspace.py) retain the 10,800 s clock, 1,000 generations, 65,536 generated tokens per call, rollover at 800,000 estimated context tokens, bounded shell time (900 s default, 3,600 s maximum) and filtered 24,000-byte output tail. No second Harbor agent timer cuts off a late receipt or counts excluded downtime. Each shell starts offline with read-only train/dev and only /work and /output persistent. |
| Selection | The workspace validates at most 200 files and 8 MiB of UTF-8 source and the required entry points. Only a successful nomination or restoration committed on time changes the active snapshot. Restores clear output. Completion, refusal, deadline and turn cap are resolved by the controller. At 1,800/3,600/7,200/10,800 s it records source identity, turns, CPU, cost and holds. Early finals carry forward. No intermediate grade is requested. |
| Handoff | [Environment plugin](bridge.py) exports only `selection.json` to Harbor. The verifier matches the artifact to the operator copy and trial ID. It resolves the source from trusted paths and validates both inventory and receipt again. The submission, controller state and evaluation directories are never Harbor guest mounts. Replacing the job configuration or loading untrusted host plugins is outside this trust model. |
| Independent replay | [judge.py](../../hlbench/judge.py) binds the supplied fingerprint before and after [evaluate.py](../../hlbench/evaluate.py). [box.py](../../hlbench/box.py) requests four cores, 16 GiB, no network/GPU, unprivileged execution and a read-only root. A fresh copy of the source rebuilds assets under 3,600 s per entry point. The scoring container uses trusted code with read-only predictions, references and source under 1,800 s. The 21,600 s outer verifier watchdog includes inventory work and all stages. It does not expand any stage limit. |
| Compression | The pinned lean image runs one encoder with the test input, then a fresh decoder with only the normalized archive and source. The probe checks that encoder state, dataset and previous output are absent at decode. The scorer verifies all 100,000,000 bytes, EOF, source size and archive size. Lower bits per byte wins. |
| Failures and cost | No resampling or Harbor retry. Keep paid and held USD, controller and replay time, unknown CPU steps, individual stage flags including both timeout and OOM, and the reason for stopping. Private per-turn records remain authoritative for messages, resets, model verification, retry costs and recovery. An interrupted controller must be reconciled before scoring. A failed gate has no numeric reward. |

## Review and reporting

Follow [D003](../../docs/MEASUREMENT.md), [D011](../../suites/ml-classics/METHODS.md), [METHODS](../../suites/ml-classics/METHODS.md) and the [result interface](../../suites/ml-classics/INTERFACE.md). The static task, replay and reward cannot prove eligibility. Check the full private transcript, executed and discarded code, library update rules, independent fitting and test inference. Neural networks and gradient descent are excluded throughout. Check data-specific restrictions such as independent speech mixtures and radar events. The harness mounts the whole test input split for these tasks. Independence within the split still needs source review.

[D013](../../docs/ELIGIBILITY.md#d013--discrete-label-assignment) requires evidence of a fixed, finite objective and actual discrete updates before allowing local assignment search. [D014](../../docs/ELIGIBILITY.md#d014--per-example-development-data) calls for inspecting exactly what crossed the author interface. Seeing a development annotation alone does not exclude a grade from this preview. Check separately for author-supplied answers, example-specific advice and access to hidden references. The filter is best effort. Preserve native grades, cost and reasons for exclusions or disputes.

The integration marks probes and replays `unavailable` for eligibility. Author deliveries await review as `pending`. The direct judge has no automatic eligibility field. No run is marked `eligible` here. Only reviewed scored deliveries can qualify. The one-trial Harbor display has no cross-task or two-wave interpretation. Keep all planned attempts, report delivery separately, and withhold a cell mean unless both grades qualify.

## Local verification

The [test report](VERIFICATION.md) separates observed parity, simulated interruptions and untested conditions.
