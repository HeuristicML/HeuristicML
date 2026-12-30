# SEVIR radar nowcasting

Forecast the next hour of radar echoes from 13 observations. **Higher is better on pooled CSI-M.** Read normalized mean squared error (MSE) alongside it. A forecast can cross the right intensity thresholds more often while moving further from the observed values.

[Three-hour ML Classics protocol](../../suites/ml-classics/METHODS.md) · [Task instructions](instruction.md) · [Results](../../suites/ml-classics/results.json)

## Replay on 256 test events

Build the [quickstart image](../../README.md) and run from the ML Classics 0.2.0 directory with fresh output directories. The [AWS Open Data Registry](https://registry.opendata.aws/sevir/) lists no use restrictions and requires no AWS account. Cite Storm EVent ImageRy (SEVIR) with your access date. [Data notes](../../DATA.md) cover the original download. Preparation reads about 3.47 GB of event data plus the catalog.

```sh
python3 -m hlbench prepare rain --scale pilot
python3 -m hlbench evaluate rain --data data/rain/pilot \
  --solution tasks/rain/baseline --out results/rain-control
python3 -m hlbench evaluate rain --data data/rain/pilot \
  --solution evidence/pilot/rain-01/solution --out results/rain-01
python3 -m hlbench examples --run results/rain-01 --data data/rain/pilot --index 0
```

The example follows the strongest pixel in the last observed frame. To compare maps, append `--control results/rain-control --png results/rain-01/forecast.png` on a host with the [plotting dependencies](../../requirements.lock). The viewer shows both forecasts and observations at +5, +15, +30 and +60 minutes. Keep targets and inspection outputs on the evaluator.

## Events, windows and the test boundary

Each [SEVIR](https://papers.nips.cc/paper_files/paper/2020/file/fa78a16157fed00d7a80515818432169-Paper.pdf) event has 49 NEXRAD vertically integrated liquid (VIL) frames at five-minute intervals on a 384 × 384 grid of 1 km pixels. VIL is a radar-derived precipitation proxy. [Preparation](prepare.py) uses [pinned S3 ranges](sources.json) and follows the [Earthformer loader](https://github.com/amazon-science/earth-forecasting-transformer/blob/7732b03bdb366110563516c3502315deab4c2026/src/earthformer/datasets/sevir/sevir_dataloader.py) in excluding missing observations and duplicate event IDs within each split.

| Split | Event time in UTC | Available events | ML Classics events | Windows |
|---|---|---:|---:|---:|
| Train | Through 2019-01-01 00:00 | 11,906 | 192 | 576 |
| Development | After train through 2019-06-01 00:00 | 3,020 | 32 | 32 |
| Test | After development | 4,053 | 256 | 256 |

The recipe ranks event IDs by a fixed hash. Training takes windows starting at frames 0, 12 and 24. Development and test take one start per event by a separate hash. **A later history contains all 12 targets of the preceding window.** The evaluator therefore mounts one test history per event. Forecast each event independently, without fitting or adapting on other test histories.

Training and development pair `input/*.npy` with `target/*.npy` by filename. Rehearse with `TEST_DIR=/data/dev bash run.sh`. At replay read `/data/test/input/*.npy`. Each history has shape `(13, 384, 384)`. Save one matching filename directly under `/output`, with shape `(12, 384, 384)`, chronological leads +5 through +60 minutes and finite values in [0, 255] as uint8, float32 or float64.

## Reading the scores

The [judge](score.py) uses [Earthformer mode 0](https://github.com/amazon-science/earth-forecasting-transformer/blob/7732b03bdb366110563516c3502315deab4c2026/src/earthformer/metrics/sevir.py). At each inclusive threshold of 16, 74, 133, 160, 181 and 219, pool hits, misses and false alarms across all pixels, lead times and windows. Divide hits by their sum plus 0.0001. CSI-M averages the six ratios equally. Per-lead scores in `metrics.json` are diagnostics. MSE uses intensities divided by 255.

| Historical program on these 256 events | CSI-M ↑ | MSE ↓ |
|---|---:|---:|
| [Dense optical flow](baseline/forecast.py) · [receipt](../../evidence/pilot/baselines.json) | 0.34961 | 0.00716474 |
| [rain-01](../../evidence/pilot/rain-01/solution/) · [receipt](../../evidence/pilot/rain-01/receipt.json) | 0.44804 | 0.00414013 |

The control estimates motion at three lags and transports the last observation. The [turn-limited pilot](../../evidence/README.md) program estimates displacement, follows moving trajectories and fits a forest to mean intensity and six exceedance probabilities. Its [workload-dependent fit](../../evidence/pilot/rain-01/solution/radar.py) uses 64 trees without temporal augmentation at both test sizes.

## Check the data and metric

The offline checks verify window assignments and exact frame overlap, exercise malformed predictions and recompute persistence from a raw intensity histogram. Persistence repeats the last frame and yields about 0.25729 CSI-M on this sample.

```sh
docker run --rm --network none -v "$PWD/tasks/rain:/task:ro" \
  -v "$PWD/data/rain/pilot:/data:ro" -v "$PWD/cache/rain:/cache:ro" hlbench:1 bash -ec '
    python /task/test_rain.py
    python /task/audit_data.py --root /data
    python /task/audit_persistence.py --cache /cache --pilot'
```

For an optional [comparison with the upstream metric](audit_upstream.py), install PyTorch only in a separate audit environment. All six threshold scores and their mean must agree within 0.000002.

```sh
git clone https://github.com/amazon-science/earth-forecasting-transformer cache/rain/earthformer
git -C cache/rain/earthformer checkout 7732b03bdb366110563516c3502315deab4c2026
python3.11 -m venv .venv-rain-audit
.venv-rain-audit/bin/python -m pip install numpy==1.26.4 torch==2.5.1 \
  torchmetrics==1.6.2 pandas==2.2.3 h5py==3.12.1 omegaconf==2.3.0
.venv-rain-audit/bin/python tasks/rain/audit_upstream.py --source cache/rain/earthformer/src \
  --root data/rain/pilot --pred results/rain-control/predictions
```

## All test examples

The [historical extension](../../evidence/diagnostics/rain.json) retained 576 training and 32 development windows. Three isolated runs rotated the offset across all 4,053 test events, covering **12,159 windows** once each. All 256 overlapping forecasts matched byte for byte. Pooling counts across folds gave rain-01 **0.44616 CSI-M** and **0.00394548 MSE**. The advantage over flow was 0.09568 CSI-M (95% interval 0.09411 to 0.09726, 4,000 paired resamples of whole events). The interval conditions on the fitted programs.

This extension allowed 57,000 seconds per fold for rain-01. The flow control used a different image and 3,600 seconds per fold. The [full replay helper](replay_full.py) needs NumPy and requests on the host, Docker for evaluation and ample disk. Allow about 31 GB of downloads, 15 GB of test data per fold and 7.2 GB per fold for uint8 predictions. The separate `full` scale also increases training and development to 35,718 and 9,060 windows.

```sh
python3 tasks/rain/replay_full.py --scale full-test --datasets data/rain --cache cache/rain \
  --solution evidence/pilot/rain-01/solution --seconds 57000 --out results/rain-01-full
```

On one [seven-output neural control](../../runs/diagnostics/earthformer/joint.py) with the same limited labels, applying the forest's decision rule to a fixed checkpoint raised CSI-M from 0.34892 to 0.38670 and worsened MSE by 5.14%. The transferred rule selected epoch 85 on development data. The mean-intensity readout peaked at epoch 63. This comparison isolates the readout change at epoch 85.

The local model had 8.66 million parameters. [Earthformer Table 6](https://arxiv.org/pdf/2207.05833#page=9) reports 15.1 million and 0.4419 CSI-M under different training and evaluation conditions. That published score supplies historical context only.
