# Results for ML Classics

Each edition publishes [results.json](results.json) and [results.csv](results.csv) under its own `suites/ml-classics/` directory. This table covers the six models in [rules.json](rules.json) for protocol 0.2.0. The repository root retains the three models on 0.1.0. Read each table with its own baselines and [feedback policy](METHODS.md#version-boundary). Native values use the reported units, with percentages on the 0–100 scale. Never average across tasks.

- `schema_version` is 1. `suite` is ML Classics. `version` identifies the protocol. The [citation](../../CITATION.cff) identifies the release. `updated_utc` is ISO 8601. `models` and `tasks` are keyed objects as in rules.json.
- `trials` has one row per planned independent attempt, including pending and failed runs. Each has `id`, `model`, `task`, `wave` (1 or 2), `status`, `delivered` (boolean or null), `eligibility`, `score`, `usd`, `held_usd`, `elapsed_s`, `turns`, `dev_cpu_s`, `unknown_cpu_steps` (commands without a CPU counter), `replay_cpu_s`, `replay_wall_s`, `reason` and `milestones`. Null means unavailable. Only `status=scored` with `eligibility=eligible` enters the main comparison. Display other numeric grades separately. Statuses include planned, running, interrupted, delivered, evaluating, scored, no_submission, refused, timeout, oom, invalid_output, solver_error and infrastructure. Eligibility is pending, eligible, excluded, disputed or unavailable.
- `milestones` records 1800/3600/7200/10800 s. Each item has `at_s`, `snapshot` (integer or null), `turns`, `usd` and `held_usd`. No intermediate test scores.
- `reason` summarizes an exclusion, a replay failure or the reason authoring stopped, in that order. A provider refusal can end development after a valid nomination. In that case the earlier program goes to replay. Always use `status` and `eligibility` to decide inclusion. The individual receipt preserves the original stopping reason separately.
- `cells` contains one row per model and task. Show `eligible` / `planned` and `delivered` / `planned`. `mean` is null until both grades are eligible. `scores` is a two-element wave-ordered list of eligible scores or nulls. Never fill blanks with zeros or a historical result.
- `baselines` contains the controls for this protocol. The [Flickr8k control](vision-control/metrics.json) scored 11.753333333333332% on 0.2.0, compared with 11.736666666666666% on 0.1.0. Training and development order stayed fixed. The same test images and captions received new private permutations. The score happens to equal the [historical pilot value](../../evidence/pilot/baselines.json), despite the different order. Compare the [permutation fingerprint](freeze.json) when identifying a gallery. The other five controls agree across protocols.
- `historical` keeps the pilot baselines and the full SEVIR test separate. The historical extension covers 12,159 windows. The current timed study uses one window from each of 256 events. The `ml-classics-v0.1` tag inside each data fingerprint identifies its serialization format. Use the suite version to identify the study.

## Usage and cost

A trial's `receipt.json` contains `billing.calls`. For each metered response, `currency` is USD or CNY, and `cost_nanos` gives the estimated charge in billionths of that currency. The [frozen prices](../../hlbench/providers.py) use reported input, cache reads, cache writes, output and, where applicable, time and context tier. A returned `created_utc_s` is a Unix timestamp. DeepSeek Flash and Qwen4-Max use CNY. The conversion is 6.6998 CNY per USD. Each request rounds up to a 0.0000001 USD unit before summation. `usd` sums settled estimates. `held_usd` tracks unresolved reservations separately.

[Setup charges](preflight.json) are separate from the trials. Each `verified_calls` pair contains zero-based positions in that provider's `calls` array for its two linked successful checks. The [authoring summary](../../research/studies/authoring/README.md) reports sums by native currency, including metered failures. No account identifiers, request handles or provider continuations are required for these calculations.

## Published waves

In a release, `published_waves` is the integer 1 or 2. The JSON and CSV preserve every registered position. Wave 1 alone includes the first attempt for every model and task. Its wave 2 rows have status `planned`, eligibility `pending`, empty milestones and no measurements or receipts. Here `planned` means outside this snapshot, regardless of live progress.

When computing delivery, eligibility or cost totals, select only the published waves. Count failures in that denominator. The frozen `cells[].planned` remains 2, and `scores` keeps both slots. A qualifying first start is 1/1 among published attempts and 1/2 of the registered plan. It has no repeat mean. An undeclared table needs both starts for every pair to pass release verification.

## Aggregate diagnostics

The reviewed export includes [diagnostics.json](diagnostics.json). Its `results_sha256` covers the sorted, compact ASCII JSON encoding of the entire result table. The [builder](../../hlbench/diagnostics.py) uses the judge's native precision, brevity penalty, CSI, MSE, recall counts, byte counts and class AP. Only eligible numeric outcomes have diagnostic entries.

Speech shows a 22-bin histogram of improvements in dB, with 2 dB steps from −16 through 28. Each bin includes its lower edge. The tails fold into the first and last bins. Zero counts as neither improvement nor degradation. The operator checks the unbinned mean, median and positive count on the judge host. Readers can verify counts and consistency with the published number of improved mixtures. Binned values alone cannot recover the mean.
