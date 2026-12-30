# A frozen radar program on new training draws

The [frozen SEVIR program](../../../../evidence/pilot/rain-01/solution/) scored **0.44804 CSI-M** when refitted on its original 192 training events, **0.44691** on a second set and **0.44748** on a third. The last two sets were unavailable during program development. We kept the 32 development windows and all 256 test windows fixed. On these two new training draws, the program averaged **0.06058 higher CSI-M** than a seven-output Earthformer variant calibrated on the same development labels. It also had lower mean squared error.

[Analysis plan](PLAN.md) · [Aggregate counts, scores and intervals](summary.json) · [Reproduction](REPRODUCE.md)

## What changed

GPT-6.3 Astra wrote [rain-01](../../../../evidence/pilot/rain-01/) in an earlier pilot. The agent used 29 of 30 calls at an estimated API cost of USD 5.28. The refits required zero additional agent calls. Each replay of this source fits motion estimates and a 64-tree forest on the supplied labels. A training row describes a sampled pixel at a forecast lead. [Sampling](../../../../evidence/pilot/rain-01/solution/radar.py#L361-L366) depends on the radar signal, so equal numbers of windows can yield different row counts.

The [draws](../draws.py) are consecutive disjoint blocks of 192 events in the fixed training order. A is the original block. The smaller B and C conditions use the first 64 events of their respective blocks. Three overlapping windows per training event give 576 or 192 labeled windows. Each test event contributes one window. MSE uses VIL divided by 255. Times cover compilation, fitting and prediction under a four-core, 16 GiB, one-hour limit.

| Fit | Train events | Sampled rows | CSI-M ↑ | MSE × 1,000 ↓ | Wall min |
|---|---:|---:|---:|---:|---:|
| A | 192 | 6,356,969 | 0.44804 | 4.14013 | 27.53 |
| A repeat | 192 | 6,356,969 | 0.44804 | 4.14013 | 28.10 |
| B | 64 | 2,495,201 | 0.44472 | 4.14937 | 23.62 |
| B | 192 | 6,301,033 | 0.44691 | 4.13949 | 28.11 |
| C | 64 | 1,816,006 | 0.44631 | 4.15777 | 24.14 |
| C | 192 | 6,566,161 | 0.44748 | 4.16459 | 28.00 |
| Dense flow | — | — | 0.34961 | 7.16474 | 0.81 |

Both fresh A replays reproduced all 256 archived forecasts byte for byte. Their paired differences in CSI-M and MSE are zero. All seven CPU runs succeeded and used 10.48 CPU hours in total before scoring. Both A replays and dense flow are also counted in the [13 independent reproductions](../../reproductions/). The four additional B and C fits used 6.82 CPU hours. These two studies therefore cover 17 distinct CPU runs.

Positive CSI-M differences and negative MSE differences favor the first fit. Brackets give paired 95% event intervals.

| First minus second | Δ CSI-M | Δ MSE × 1,000 |
|---|---:|---:|
| B, 192 − 64 | +0.00219 [+0.00087, +0.00364] | −0.00987 [−0.01905, −0.00022] |
| C, 192 − 64 | +0.00117 [−0.00020, +0.00256] | +0.00681 [−0.00720, +0.02061] |
| Mean of B and C, 192 − 64 | +0.00168 [+0.00068, +0.00275] | −0.00153 [−0.00916, +0.00601] |
| B − A at 192 | −0.00113 [−0.00210, −0.00014] | −0.00064 [−0.01062, +0.00934] |
| C − A at 192 | −0.00057 [−0.00204, +0.00094] | +0.02445 [+0.01073, +0.03977] |
| C − B at 192 | +0.00057 [−0.00111, +0.00227] | +0.02509 [+0.01142, +0.03945] |
| C − B at 64 | +0.00159 [−0.00002, +0.00319] | +0.00841 [−0.00933, +0.02652] |
| A − dense flow | +0.09844 [+0.09002, +0.10591] | −3.02461 [−3.38012, −2.68004] |

**What nesting preserves.** Every smaller draw's raw windows recur in the larger draw. The program [sorts filenames](../../../../evidence/pilot/rain-01/solution/radar.py#L13) and [seeds pixel sampling](../../../../evidence/pilot/rain-01/solution/radar.py#L522-L536) by `911 + 199 × index`. A follow-up [manifest check](audit.py) found that adding files changed this seed for **191 of 192 shared windows in B and all 192 in C**. The solver also [refits motion](../../../../evidence/pilot/rain-01/solution/radar.py#L646-L674) and rebuilds the sampled rows. Each tree still draws [830,000 rows with replacement](../../../../evidence/pilot/rain-01/solution/forest.cpp#L48-L60) from the resulting pool.

The size comparison therefore measures the complete frozen procedure. It cannot isolate the effect of appending labels to an otherwise unchanged training matrix. Both larger fits raised CSI-M. The interval for C includes zero and the two MSE changes point in opposite directions.

## Matched neural fits

The [seven-output neural control](../neural/PLAN.md) saw the same 576 training windows, 32 development windows and 256 test windows as the corresponding 192-event solver fit. This matches the inputs at refit time. The frozen program and its cutoffs already reflect development on draw A. The primary neural readout calibrated its own six sets of twelve cutoffs on development data. The secondary readout transferred only the forest's [cutoffs and intensity-band reconstruction](../../../../evidence/pilot/rain-01/solution/radar.py#L572-L586). The forest alone applied [context adjustments and temporal and spatial smoothing](../../../../evidence/pilot/rain-01/solution/radar.py#L605-L622).

Each readout selected its own epoch by maximum development CSI-M over 100 epochs. A0, A1 and A2 index three neural seeds paired with the same solver fit on A. B0 and C0 use seed 0. [Fresh A0](../neural/REPRODUCE.md) diverged numerically from the earlier neural training run despite sharing its seed. An initial [development replay failure](../neural/REPRODUCE.md#development-replay-incident) was resolved before test scoring, preserving all selected checkpoints and cutoffs.

The table uses only the new calibrated fits. Each difference subtracts the neural grade from the corresponding solver grade.

| Fit | Epoch | Neural CSI-M | Neural MSE × 1,000 | Δ CSI-M | Δ MSE × 1,000 |
|---|---:|---:|---:|---:|---:|
| A0 | 65 | 0.37892 | 5.76599 | +0.06912 [+0.06148, +0.07685] | −1.62585 [−1.82831, −1.43388] |
| A1 | 97 | 0.38870 | 5.52627 | +0.05934 [+0.05235, +0.06651] | −1.38614 [−1.55476, −1.22282] |
| A2 | 66 | 0.38342 | 5.59847 | +0.06462 [+0.05539, +0.07448] | −1.45833 [−1.77091, −1.22447] |
| B0 | 75 | 0.38230 | 5.75929 | +0.06460 [+0.05679, +0.07144] | −1.61980 [−1.82191, −1.43217] |
| C0 | 75 | 0.39093 | 5.54370 | +0.05655 [+0.05092, +0.06174] | −1.37912 [−1.55172, −1.20765] |

The [transferred cuts](../neural/summary.json) improved both neural metrics over independent calibration in every fit. The frozen solver achieved higher CSI-M and lower MSE against each of the five fits under both readouts.

| Neural readout | Mean solver gap over | Δ CSI-M | Δ MSE × 1,000 |
|---|---|---:|---:|
| Calibrated | Three A seeds | +0.06436 [+0.05684, +0.07223] | −1.49011 [−1.70570, −1.29866] |
| Calibrated | B0 and C0 | +0.06058 [+0.05418, +0.06628] | −1.49946 [−1.67776, −1.32541] |
| Transferred cuts | Three A seeds | +0.05768 [+0.05160, +0.06412] | −1.28983 [−1.44339, −1.14272] |
| Transferred cuts | B0 and C0 | +0.05584 [+0.04993, +0.06099] | −1.27703 [−1.43329, −1.12541] |

**Exploratory draw sensitivity.** Relative to A0, the mean B0/C0 gap in CSI-M changed by −0.00854 [−0.01321, −0.00407] with calibration and by −0.00347 [−0.00768, +0.00067] with transferred cuts. A0 happened to be the lowest-scoring calibrated fit on A. These contrasts depend on a single initialization per draw. The [aggregate record](summary.json) includes the corresponding MSE changes and every individual comparison.

## How far the comparison reaches

We fixed the [analysis](PLAN.md) before inspecting these new scores. We already knew the original pilot and larger historical test results. This follow-up reuses the pilot test sample. It measures refitting one program within SEVIR.

Brackets show pointwise 95% percentile intervals from 4,000 shared resamples of the 256 test events. Each draw pools contingency counts before computing six CSI ratios and their mean. Differences use the same sampled events on both sides. Averages give equal weight to the specified fits, with no averaging of predictions. Values are rounded after subtraction.

The intervals condition on the observed fits. They omit training, calibration and authoring variability. Nearby events can share weather systems. Two new training draws and one neural seed on each give limited evidence about other draws. The models had different compute budgets and design histories. The [architecture audit](../neural/ARCHITECTURE.md) explains why the historical full-data Earthformer score cannot serve as a paired control here.
