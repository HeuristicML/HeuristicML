# Can the frozen radar program fit other labeled events?

30 December 2026. Analysis specified before inspecting the new replay, refit or neural scores. The pilot, including this test sample, and the earlier full-test diagnostics were already known. This is a post-freeze study of one program. It does not introduce new agent starts or a new test set.

## Fixed data and procedures

Use pilot fold 0. Each of 256 distinct test events contributes one 12-frame window. Hold the test and 32 development windows fixed. Use the first three disjoint blocks of 192 events from the deterministic training order. The first block A was available during program development. The [draw recipe](../draws.py) defines B and C and takes the first 64 events in each as its nested smaller set. Each training event supplies three windows. Refit the frozen rain-01 program from scratch for each condition. The first new replay on A is the reference. Keep its repeat and the historical result separate. Check the dense-flow baseline on the same test windows.

The seven-output neural control has three fits on A (seeds 0, 1, 2) and one each on B and C (seed 0). Use 192 training events for each of these fits. Use its own development-calibrated readout as the primary comparator and the transferred decision rule as a secondary comparator. Each selects its own epoch on development CSI-M. Keep same-checkpoint interventions and other readouts in the neural study. Neither seed nor readout is chosen by test performance.

## Comparisons

1. For B and C separately compare 192 minus 64 events. Average these two score differences equally. Compare C minus B at each size and each full-size refit minus A. Report absolute grades and differences. An effect that reverses across the two draws weakens a claim that the larger fit helps consistently.
2. Compare the A repeat minus the first replay and the first replay minus dense flow. Check forecast hashes between repeats and against the original program's archived A forecasts. If repeat variation rivals a draw effect, flag it.
3. For each neural readout above, compare rain-01 minus each matched fit. Report A against each seed and the mean of the three scores. Give B and C separately and their equally weighted mean gap. Compare the change in that gap from A seed 0 to the B/C average to describe draw sensitivity. Label this last contrast exploratory. Averaging scores never pools separate fits' predictions.
4. Report failed or missing conditions and exclude only contrasts requiring them. Do not silently replace a failed first replay with its repeat or impute grades. Stop on data or scoring disagreement and investigate before reporting.

## Computation and scope

For each grade or paired difference report pooled CSI-M and MSE on values divided by 255. Match [Earthformer mode 0](https://github.com/amazon-science/earth-forecasting-transformer/blob/7732b03bdb366110563516c3502315deab4c2026/src/earthformer/metrics/sevir.py#L19-L45). Sum hits, misses and false alarms over all pixels, leads and windows before forming the ratio at each of 16, 74, 133, 160, 181 and 219. Add 0.0001 to each denominator. Average the six ratios. Cross-check the native scorer's contingency counts, squared error, scores and manifests. Check disjoint and nested training draws, identical evaluation events, and equal per-event target-positive counts across all systems.

Draw 256 events with replacement 4,000 times from the sorted event IDs with NumPy PCG64 seed 20261230. Reuse the same draws for all conditions and recompute each pooled score from event totals. Report the 2.5th and 97.5th percentiles of the resampled statistic using linear interpolation. Each interval is pointwise and conditional on the fitted systems and observed event pool. Events can share weather systems. These intervals do not capture variability over training draws, fitting seeds, agent development, model selection or distribution shift. The B/C comparison describes two draws. It cannot establish a population learning curve or a general neural performance limit.

Keep forecasts, targets, manifests with event records and per-event reductions private. Release aggregate grades, paired estimates, intervals and provenance digests.
