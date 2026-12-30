# Reproduce the seven-output control

Run from the repository root. The control is a separate scientific experiment.
Keep its Python environment, source, weights and results out of all participant
mounts.

## Check the archive without a GPU or SEVIR

```bash
python -B research/studies/refit/neural/summarize.py
```

This needs NumPy. It checks the fit and grader digests, the [architecture
inventory](architecture.json), independent checkpoint choices, reused
checkpoints, all 35 grades from native pooled counts and squared errors, and
the resulting score differences. The public files contain aggregate counts and
hashes. Reconstructing the bootstrap intervals requires local per-event records
from a replay.

## Prepare and audit

Use a separate Python 3.12 environment on Linux with PyTorch for the host GPU.
The recorded environment used Python 3.12.16, PyTorch 2.14.0+cu130, NumPy 2.3.5,
einops 0.8.2 and PyYAML 6.0.5. Data preparation also needs requests. The CPU
audit needs the same model source and a Torch installation. A pretrained
checkpoint is unnecessary.

```bash
S=research/studies/refit/neural
D="$PWD/work/radar-control"
mkdir -p "$D"
git clone https://github.com/amazon-science/earth-forecasting-transformer "$D/earthformer"
git -C "$D/earthformer" checkout 7732b03bdb366110563516c3502315deab4c2026
cfg="$D/earthformer/scripts/cuboid_transformer/sevir/earthformer_sevir_v1.yaml"
export PYTHONPATH="$D/earthformer/src" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
CUDA_VISIBLE_DEVICES='' python -B "$S/test_control.py" -v
CUDA_VISIBLE_DEVICES='' python -B "$S/audit.py" --config "$cfg" > "$D/architecture.json"
diff "$S/architecture.json" "$D/architecture.json"
```

The [pilot recipe](../../../../tasks/rain/README.md) and [draw script](../draws.py)
materialize three full-sized training draws, plus the two smaller draws used
only for the frozen solver. The 864 unique events require about 6.24 GB of
raw event transfers on an empty cache, plus the catalog. Allow 25 GB for the
prepared data, cache and selected checkpoints, separately from the environment
and upstream checkout. Check the data audits before training.

```bash
python -B tasks/rain/prepare.py --scale pilot --root "$D/rain" --cache "$D/cache"
python -B tasks/rain/audit_data.py --root "$D/rain"
python -B "$S/../draws.py" --cache "$D/cache" --pilot "$D/rain" --out "$D"
cat "$D/rain-refitB192.audit.json" "$D/rain-refitC192.audit.json"
```

## Fit, freeze, grade

These loops run sequentially on one visible GPU. Independent runs can use
separate GPUs. Start with a fresh output directory. Each fit reads only train
and dev arrays and the manifest. The top-level seed in each training record
controls initialization and shuffle. The nested optimizer seed is the original
YAML default. All runs disable early stopping and use 1,800 AdamW updates.
The grader checks the selected weights and exactly replays their dev metrics
and cutoffs before reading the test arrays. Keep the same device and software
for fitting and grading. Different builds or devices can change numerical
results across reproductions. Even the same seed on the same GPU model can
yield a different training trajectory. A0 reproduced the earlier three
development CSI-M readouts through epoch 13. At epoch 14 the transferred
rule differed by about −0.000000535 in CSI-M. Later differences grew.
The cause is unresolved.

```bash
set -e
F="$D/fits"
for stage in fit grade; do
  for run in A0 A1 A2 B0 C0; do
    case "$run" in
      A*) data="$D/rain" ;;
      B0) data="$D/rain-refitB192" ;;
      C0) data="$D/rain-refitC192" ;;
    esac
    args=()
    if [ "$stage" = fit ]; then args=(--run "$run"); fi
    python -B "$S/$stage.py" --dataset "$data" --config "$cfg" --out "$F/$run" "${args[@]}"
  done
done
python -B "$S/summarize.py" --records "$F" --events "$F" --out "$D/summary.json"
```

The final command verifies event-level contingency totals and squared errors,
then computes the paired event intervals for these fits. Compare grades in
`$D/summary.json` with [the archived summary](summary.json). Timestamps and
serialized checkpoints need not have identical digests. Keep the raw arrays,
per-event files and model checkpoints local.

## Development replay incident

The first grading process stopped at the development check on all five fits
before reading any test array. It had constructed and loaded the model inside
`torch.inference_mode()`. Training built ordinary parameters and enabled
inference mode only for prediction. The [development-only diagnostic](replay.py)
repeated both construction and loading paths using each fit's seed, the same
32 development windows in batches of two, and all 17 selected checkpoints.
The loaded state tensors equaled the saved tensors in both paths.

With inference-mode construction, the largest absolute development CSI-M
difference using the frozen calibration was 0.00001937. Refitting the cutoffs
in that path changed 264 of 1,224 entries, by as much as 0.273, with a largest
absolute CSI-M difference of 0.00001002. The exact PyTorch mechanism is unknown.
With ordinary construction, every development score, MSE and cutoff replayed
exactly. The [grader](grade.py) therefore uses the same construction as the
fit and retains the exact check. We kept all training receipts, selected epochs,
weights and cutoffs unchanged. The [pre-test checksums](receipts/freeze.json)
bind the five existing fits to the corrected grader.

Each run has a `replay.json` record. Its deltas are replay minus the development
record. The `calibrated` field recomputes cutoffs, while `frozen` applies the
original cutoffs. For a local diagnostic, run the command below separately
after fitting, with the corresponding paths for each desired cell.

```bash
python -B "$S/replay.py" --dataset "$D/rain" --config "$cfg" --out "$F/A0"
```
