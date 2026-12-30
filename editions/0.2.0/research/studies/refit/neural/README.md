# A matched radar control with independent calibration

**Cutoffs fitted on 32 development windows gave higher development CSI-M
and higher development MSE in all five fits. On 256 test events the
transferred rule had higher CSI-M and lower MSE in every fit.**
Its test gain in pooled CSI-M ranged from 0.00341 to 0.00981 when each
readout chose its own epoch and from 0.00329 to 0.00767 when both used
the rule's checkpoint. The CSI-M reversal is consistent with overfitting
to a small development sample. All five fits share the same development
and test sets.

This is a scientific control outside the participant track. We chose
development calibration as the primary comparator [before training](PLAN.md)
and retain the stronger test result as a secondary comparison. See the
[paired solver comparison](../analysis/README.md), [aggregate results](summary.json),
[architecture audit](ARCHITECTURE.md) and [reproduction instructions](REPRODUCE.md).

## Each readout chooses its own epoch

All five networks trained on 576 windows from 192 events. A0, A1 and A2 use
the original training draw with seeds 0, 1 and 2. B0 and C0 use disjoint
[training draws](../draws.py) at seed 0. Each readout selects its earliest
maximum pooled development CSI-M from 100 epochs. Each table cell gives
**test CSI-M ↑ / MSE × 1,000 ↓**. MSE uses intensities divided by 255.

| Fit | Calibrated | Transferred rule | Fixed 0.5 | Rounded intensity |
|---|---:|---:|---:|---:|
| [A0](receipts/A0/metrics.json) | 0.37892 / 5.766 | 0.38873 / 5.424 | 0.35323 / 5.286 | 0.35028 / 5.241 |
| [A1](receipts/A1/metrics.json) | 0.38870 / 5.526 | 0.39284 / 5.441 | 0.34370 / 5.189 | 0.35741 / 5.184 |
| [A2](receipts/A2/metrics.json) | 0.38342 / 5.598 | 0.38952 / 5.425 | 0.35457 / 5.307 | 0.36490 / 5.163 |
| [B0](receipts/B0/metrics.json) | 0.38230 / 5.759 | 0.38837 / 5.467 | 0.34725 / 5.375 | 0.33095 / 6.261 |
| [C0](receipts/C0/metrics.json) | 0.39093 / 5.544 | 0.39434 / 5.391 | 0.35990 / 5.209 | 0.36241 / 5.190 |

On A, the three-seed mean CSI-M is 0.38368 with calibration and 0.39036
with the transferred rule. B and C have one seed each. The [training
records](receipts/) give all development scores, calibration tables, seeds,
source hashes and chosen epochs. The four readouts selected three or four
distinct epochs per fit.
For B0 the rule improved both test metrics over the independently chosen
intensity checkpoint. On the other four fits the rule raised CSI-M and MSE.

## Hold weights fixed

The separate intervention fixes the checkpoint chosen by the transferred
rule. This favors that readout during selection. The table compares it with
the intensity channel of the **same** network. The MSE change is relative
to the intensity forecast. Intervals use 4,000 paired resamples of whole test
events, recomputing pooled counts on each draw.

| Fit | Epoch | Intensity CSI-M | Rule CSI-M | Rule gain [95% interval] | MSE change |
|---|---:|---:|---:|---:|---:|
| A0 | 61 | 0.32825 | 0.38873 | +0.06048 [0.05007, 0.07038] | +5.58% |
| A1 | 91 | 0.34348 | 0.39284 | +0.04936 [0.04179, 0.05691] | +4.89% |
| A2 | 53 | 0.36490 | 0.38952 | +0.02462 [0.01988, 0.02918] | +5.08% |
| B0 | 71 | 0.33860 | 0.38837 | +0.04977 [0.04028, 0.05884] | +5.03% |
| C0 | 75 | 0.35597 | 0.39434 | +0.03837 [0.03273, 0.04370] | +5.29% |

Each interval conditions on the fitted systems and observed event pool.
Weather events can be dependent. The intervals omit variability from training,
development selection, seeds and distribution shift. The [summary](summary.json)
also reports intervals for calibrated minus rule under both selection policies.
All ten of those CSI-M intervals lie below zero.

## What transferred

The [seven-output head](../../../../runs/diagnostics/earthformer/joint.py#L17-L53)
regresses six event indicators and one normalized intensity. The targets and
relative error weights follow the [forest's split objective](../../../../evidence/pilot/rain-01/solution/forest.cpp#L90-L103)
and [final weights](../../../../evidence/pilot/rain-01/solution/radar.py#L669-L674).
All four readouts share this training procedure.

* **Transferred rule** uses the forest's [cutoffs and band reconstruction](../../../../evidence/pilot/rain-01/solution/radar.py#L572-L586).
  Choose the highest intensity threshold whose event score strictly exceeds
  its cutoff. Move the rounded intensity to the closest code in that
  band. The network omits the forest's [context corrections and temporal
  and spatial smoothing](../../../../evidence/pilot/rain-01/solution/radar.py#L589-L633).
* **Calibrated** fits 72 cutoffs to development labels at each
  epoch. For each event threshold from high to low, [the optimizer](calibrate.py)
  fixes positives implied by higher events and maximizes pooled CSI over all
  12 lead cutoffs on a 0.001 grid using [fractional programming](https://doi.org/10.1287/mnsc.13.7.492).
  The order across the six events is greedy. The same development data choose
  the checkpoint. No forest cutoffs enter calibration.
* **Fixed 0.5** uses that cut for all leads and events with the same band
  reconstruction. **Rounded intensity** uses the clipped mean channel alone.

## Reproducibility and limits

The [pre-test record](receipts/freeze.json) covers all five fits and 17
distinct selected checkpoints. A [development replay discrepancy](REPRODUCE.md#development-replay-incident)
halted the first grading attempts before they read test arrays. Matching
the construction mode used at fit time restored exact development scores,
errors and cutoffs. Training took 6.47 A800 GPU-hours in total, one GPU per
fit in parallel. Successful grading took another 0.14 GPU-hours. These
figures exclude setup, interrupted grading and the development diagnostic.
All 35 reported grades use [the native scorer](../../../../tasks/rain/score.py)
with NumPy and Torch contingency counts checked on every forecast.
They cover 33 distinct fit, epoch and readout combinations. A2 selected
epoch 53 for both the mean and the transferred rule. C0 selected epoch 75 for
both calibration and the rule. In those cases the two comparison tables
reuse a readout exactly. All comparisons share the same 256 test events.

A0 repeats the initial seed of the [earlier control](../../../../evidence/README.md#additional-measurements).
The two rule results both round to 0.38873 on the pilot. Their chosen epochs
(61 here and 85 earlier), contingency counts and MSE differ. The earlier
12,159-window study remains separate. The current study matches labels and
test scope with rain-01. It does not match compute, architectures or feature
engineering. The pinned seven-output model has 8,659,779 parameters. We
could not reconcile its upstream base with the paper's 15.1M description.
A comparison with this specific low-data model cannot establish a general
neural performance limit.
