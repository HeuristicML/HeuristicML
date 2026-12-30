# Development and delivery

The [ML Classics protocol](../../../suites/ml-classics/METHODS.md) puts the same elapsed-time ceiling on different systems. Actual interaction counts, internal reasoning, cached inputs, tool time, expenditures and interruption patterns can differ. A nomination records which program the author chose to put forward by that point. It does not establish that the program will run, qualify or earn a high grade.

[Programs and native outcomes](../../../trials/README.md) · [Reading replay receipts](EXECUTION.md) · [Separate release replays](ACCEPTANCE.md) · [Review criteria](../../../docs/ELIGIBILITY.md)

## What the summary counts

Run the following from `editions/0.2.0/` in a complete release checkout with Python 3.10+.

```sh
python3 -B research/studies/authoring/summarize.py --check research/studies/authoring/summary.json
```

The [script](summarize.py) counts only [published waves](../../../suites/ml-classics/INTERFACE.md#published-waves). A first-wave snapshot has six starts per model, 36 overall and an empty `repeat_measurements` object. The two-wave snapshot has twelve per model and 72 overall. Check deliveries, numeric outcomes, eligible numeric outcomes and stopping reasons separately. A provider refusal can leave a usable earlier nomination. In that case the stopping reason is a refusal, while delivery and replay have their own status.

The four checkpoints describe one observed three-hour trajectory. An explicit early final choice carries forward. At a checkpoint, an unchanged digest can include a program restored after further experiments. The summary counts distinct sources within each attempt. The median time to first nomination is conditional on an attempt having at least one successful nomination. The study grades the last choice only. It cannot tell us what a one-hour deadline or retrospective selection of the best hidden grade would have done.

For each model and task, `repeat_measurements` gives the signed change and absolute gap in the task's own units when both attempts qualify. Two draws give limited evidence about repeatability. The field `individual_review_sensitivity` shows what the same cell would look like if one numeric result changed inclusion status. It leaves the other attempt alone. A missing grade cannot be restored by changing a method decision. A single qualifying outcome remains a single observation, with no two-start mean.

## Costs and timing

- Each metered call retains its native `currency` and integer `cost_nanos`. Divide by one billion for the amount in that currency. `api.native_nanos` sums by currency. DeepSeek Flash and Qwen4-Max use CNY. The other profiles use USD. The [frozen tariff](../../../hlbench/providers.py) converts CNY at 6.6998 per USD and rounds each charge up to a 0.0000001 USD unit before summation. DeepSeek uses its peak tariff when the creation time is unavailable and a weekday schedule otherwise. Holiday adjustments and vendor discounts may change an invoice.
- Usage-based USD figures apply the archived standard rates to token counts and include failed generations with receipts. The preflight total is separate. A hold records the conservative reservation for a request with unknown billed usage. The sum including holds measures budget exposure. It can differ from a vendor invoice.
- Total input includes cached reads. Some systems meter internal state differently. Output includes reported thinking tokens. Missing reasoning fields remain unavailable. A different tokenization, cache or service tier can change cost without changing the learned program.
- Shell and API durations are sums over observed operations. CPU figures omit unavailable counters. Replay totals count only the program's entry points. Judge time is separate. Failures and provider recovery are visible in the receipts. Concurrent attempts make summed durations longer than the wall time of the experiment.
- Billing events give the initial reservation and the creation and last-update times relative to the trial's start. The [verifier](../../../verify.py) uses these, the incident durations and the model reply times to reconstruct each checkpoint. A long shell operation can count as a model turn before its final CPU total becomes available. The time taken by retries can overlap the reported API duration.
- Provider-specific response handles, private messages, raw data and machine details are excluded from the public receipts. A response digest binds the operator's original record. Outside readers can verify the arithmetic and public source identities. Vendor provenance and the contents of a discarded experiment cannot be established from a digest alone.

## Interruptions

The summary splits metered responses at 32,768 output tokens and lists unsuccessful turns and their costs. This diagnostic originated with earlier failures on protocol 0.1.0. The requested generation ceiling is 65,536 tokens including reasoning. An interrupted response retains its usage charge when available. A failed or incomplete response can trigger a context reset in the same workspace. Counts and causes appear in each receipt. A refusal can preserve an earlier nomination.

The [method review](../../../docs/ELIGIBILITY.md) evaluates data handling separately from optimization and architecture. The [feedback rules](../../../suites/ml-classics/METHODS.md#version-boundary) changed after protocol 0.1.0.
