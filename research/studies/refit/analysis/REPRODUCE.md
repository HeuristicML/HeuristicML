# Reproduce the paired radar comparisons

Run from the repository root. We used Python 3.12 and NumPy 1.26.4 locally and NumPy 2.3.5 on the replay host. No GPU or model API is needed to check published point estimates.

## Offline check

```bash
P=research/studies/refit
python3 -B "$P/analysis/test_analysis.py"
python3 -B "$P/analysis/compare.py" --check "$P/analysis/summary.json" --receipts "$P/neural/receipts"
```

The [aggregate record](summary.json) stores six pooled (hits, misses, false alarms) triples in increasing threshold order and the raw squared-error sum for each system. `grades` and `contrasts` report each metric as [estimate, lower bound, upper bound]. MSE is in normalized units. Multiply by 1,000 to match the display tables. `gap` always means the frozen program minus its matched neural control. For example, `gap_calibrated_B0` compares the 192-event B refit with the corresponding seed-0 calibrated control.

The offline check recomputes all point estimates, checks the shared target-positive totals, compares the neural receipts and validates the interval format. Pooled totals alone cannot reconstruct the paired intervals. Recomputing them requires the private per-event reductions from a replay.

## Rebuild the data and run seven CPU replays

Follow the [SEVIR setup](../../../../tasks/rain/README.md) for Docker and the `hlbench:1` image. Install requests alongside NumPy for the [draw script](../draws.py). Use fresh run directories. Set `RAIN_SOLUTION` if the frozen solver is stored elsewhere. Keep all local evaluation files outside the public archive. The draw script downloads missing VIL events if the cache lacks them. If the neural study already prepared the same five data directories, skip the prepare and draw commands.

```bash
set -eu
P=research/studies/refit
D="$PWD/work/radar-control"
S="$PWD/results/refit"
X="$S/private"
C="$D/cache"
F="${RAIN_SOLUTION:-evidence/pilot/rain-01/solution}"
python3 -B -m hlbench prepare rain --root "$D/rain" --cache "$C"
python3 -B "$P/draws.py" --pilot "$D/rain" --cache "$C" --out "$D"
python3 -B "$P/analysis/audit.py" --data "$D" --out "$X"

for trial in rain-01 rain-repeat rain-base rain-refitB64 rain-refitB192 rain-refitC64 rain-refitC192
do
    source_dir="$F"
    data_dir="$D/rain"
    case "$trial" in
        rain-base) source_dir=tasks/rain/baseline ;;
        rain-refit*) data_dir="$D/$trial" ;;
    esac
    python3 -B -m hlbench evaluate rain --solution "$source_dir" --data "$data_dir" --out "$S/$trial"
done
python3 -B "$P/analysis/reduce.py" --data "$D" --results "$S" --out "$X"
```

[Audit](audit.py) checks pinned manifests, disjoint training IDs and event hashes, exact prefix nesting, shared evaluation windows and byte identity across development and test arrays. It rebuilds each complete 49-frame training event from its three overlapping windows and checks the original raw event hash. [Reduction](reduce.py) checks source and forecast hashes, replay limits, scorer identity and successful execution. It uses byte histograms to recount hits independently of the [native scorer](../../../../tasks/rain/score.py). At a given cutoff, a hit is a pixel for which the lower of the predicted and true values reaches that cutoff. It compares every threshold and lead count, total squared error, CSI and MSE with the original grading receipts.

For byte-for-byte comparisons, the source and prediction digests are SHA-256 over the UTF-8 encoding of Python `json.dumps(file_hashes, sort_keys=True)`, where each relative path maps to a file's SHA-256. Trial and metrics hashes cover the exact receipt files. Timestamps and timings can change their digests. The solver compiles C++ with `-march=native`, so reproduction on another CPU can change numerical results.

## Combine with the matched controls

Follow the [neural replay instructions](../neural/REPRODUCE.md) to train and grade the five controls separately. The prepared data are reusable. Point `N` at the resulting parent directory. Each A0, A1, A2, B0 and C0 directory must contain `training.json`, `metrics.json` and `events.npz`. Checkpoints and network dependencies are unnecessary for this final step.

```bash
P=research/studies/refit
S="$PWD/results/refit"
X="$S/private"
N="$PWD/work/radar-control/fits"
python3 -B "$P/analysis/compare.py" --solver "$X" --neural "$N" --out "$S/summary.json"
python3 -B "$P/analysis/compare.py" --check "$S/summary.json" --receipts "$N"
```

[Comparison](compare.py) checks fit and manifest identities, selection from 100 development grades per readout, ordered event IDs, per-event target-positive counts and neural scores. It applies the [prespecified bootstrap](PLAN.md) to all conditions together. The two scripts can also analyze a subset. Pass successful trial names such as `--trials A192 B64 B192` to `reduce.py` and `--partial` to `compare.py` both when building and checking a partial report. Missing conditions are listed explicitly, and only fully available contrasts are computed. Record any failure reasons alongside such a report.
