# Results for ML Classics

The human interface may read `suites/ml-classics/results.json` in this checkout. The publication bundle will include the same relative path. Each version is a complete JSON object replaced atomically. Consume only the fields listed, ignore unknown additions and do not read private logs. Schema v1 uses the models and tasks in [rules.json](rules.json). Native values are numbers in the reported units, with percentages on the 0–100 scale. Never average across tasks.

- `schema_version` is 1. `suite` is ML Classics. `version` is the planned release. `updated_utc` is ISO 8601. `models` and `tasks` are keyed objects as in rules.json.
- `trials` has one row per planned independent attempt, including pending and failed runs. Each has `id`, `model` (astra, opus, carbon), `task`, `wave` (1 or 2), `status`, `delivered` (boolean or null), `eligibility`, `score`, `usd`, `held_usd`, `elapsed_s`, `turns`, `dev_cpu_s`, `replay_cpu_s`, `replay_wall_s`, `reason` and `milestones`. Null means unavailable. Only `status=scored` with `eligibility=eligible` enters the main comparison. Display other numeric grades separately. Statuses include planned, running, interrupted, delivered, evaluating, scored, no_submission, refused, timeout, oom, invalid_output, solver_error and infrastructure. Eligibility is pending, eligible, excluded, disputed or unavailable.
- `milestones` records 1800/3600/7200/10800 s. Each item has `at_s`, `snapshot` (integer or null), `turns`, `usd` and `held_usd`. No intermediate test scores.
- `reason` summarizes an exclusion, a replay failure or the reason authoring stopped, in that order. A provider refusal can end development after a valid nomination. In that case the earlier program goes to replay. Always use `status` and `eligibility` to decide inclusion. The individual receipt preserves the original stopping reason separately.
- `cells` contains one row per model and task. Show `eligible` / `planned` and `delivered` / `planned`. `mean` is null until both grades are eligible. `scores` is a two-element wave-ordered list of eligible scores or nulls. Never fill blanks with zeros or a historical result.
- `baselines` contains the numeric controls for the timed comparison. For Flickr8k this is 11.736666666666666 on the fresh gallery. For the earlier historical comparison use `historical.baselines` instead, including 11.753333333333332 on the retired gallery. The other five controls agree. `historical` is intentionally distinct from these new trials. In particular the historical SEVIR full test spans 12,159 windows. The new comparison is on 256 events.

## Published waves

In a release, `published_waves` is the integer 1 or 2. The JSON and CSV preserve all 36 protocol positions. Wave 1 alone includes the first attempt for every model and task. Its 18 wave 2 rows have status `planned`, eligibility `pending`, empty milestones and no measurements or receipts. Here `planned` means outside this snapshot, regardless of live progress.

When computing delivery, eligibility or cost totals, select only the published waves. Count failures in that denominator. The frozen `cells[].planned` remains 2, and `scores` keeps both slots. A qualifying first start is 1/1 among published attempts and 1/2 of the registered plan. It has no repeat mean. An undeclared table needs all 36 attempts to pass release verification.

## Aggregate diagnostics

The reviewed export includes [diagnostics.json](diagnostics.json). Its `results_sha256` covers the sorted, compact ASCII JSON encoding of the entire result table. The [builder](../../hlbench/diagnostics.py) uses the judge's native precision, brevity penalty, CSI, MSE, recall counts, byte counts and class AP. Only eligible numeric outcomes have diagnostic entries.

Speech shows a 22-bin histogram of improvements in dB, with 2 dB steps from −16 through 28. Each bin includes its lower edge. The tails fold into the first and last bins. Zero counts as neither improvement nor degradation. The operator checks the unbinned mean, median and positive count on the judge host. Readers can verify counts and consistency with the published number of improved mixtures. Binned values alone cannot recover the mean.
