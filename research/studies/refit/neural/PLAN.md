# Matched radar control · selection plan

30 December 2026 · Locked before the five fits. We know the earlier pilot and
full-test outcomes. This is a follow-up on a reused test set. No new variant,
criterion or training run is chosen using these follow-up grades.

**Decision.** Estimate how the frozen rain-01 program compares with a specific
neural control under the same small labeled-data budget. A change of direction
across initializations, training draws, readout choices or metrics would limit
the comparison. A control trained with gradients is outside the participant
track. No compute matching, paper replication or head-to-head claim against
published scores is intended.

* Fit the [seven-output variant](../../../../runs/diagnostics/earthformer/joint.py)
  from scratch on draws A, B and C with seed 0 and on A with seeds 1 and 2.
  A0 repeats the old seed to recover the independently selected checkpoints.
  A1/A2 vary initialization and shuffle. B0/C0 vary the 192 training events at
  fixed seed. Each draw contains 576 training windows. Use the same 32 dev
  windows and one fixed pilot window per each of 256 distinct test events.
  The [draw recipe](../draws.py) excludes the small nested draws here.
* Use the pinned v1 architecture and optimizer schedule from the earlier control.
  Run all 100 epochs (18 updates each, no early stopping). Each readout separately
  selects its earliest highest pooled dev CSI-M checkpoint among all 100.
  No selection across readouts, starts or training draws. Save the selection,
  every epoch's losses, scores and calibrated cuts, checkpoint hashes and
  manifest hash before testing. Stop and record a failed or nonfinite fit.
  After a verified infrastructure interruption restart the same cell unchanged.
* The primary neural readout is **calibrated**. Each epoch, fit six sets of
  twelve lead-specific probability cutoffs using dev labels alone. Start at
  intensity 219, then 181, 160, 133, 74, 16. Each more intense positive
  forces all lower threshold predictions positive. Conditional on these
  decisions, maximize the current event's pooled CSI across leads on the
  0.000 to 1.000 grid in steps of 0.001, preferring larger cuts on ties.
  This greedy order need not maximize the joint six-threshold mean.
  Dev selection reuses calibration data and can overfit. Only test grades
  estimate held-out performance. The cutoff fitting procedure takes no values
  from the submitted forest. The seven training targets and relative loss
  weights remain informed by that program.
* **Rule** uses the [submitted cutoffs](../../../../runs/astra/rain-01/solution/radar.py#L572-L586).
  **Half** uses 0.5. For all three event readouts, clamp event scores to [0,1],
  choose the highest event with score strictly above its cut and move the
  rounded, clipped mean to the closest code in that band. **Mean** uses the
  rounded, clipped intensity alone. Also compare all four readouts on just
  the rule-selected checkpoint, with calibration from that epoch. This separate
  intervention holds weights fixed while favoring the rule for selection.
* Report pooled CSI-M and normalized MSE for every run and readout. Report
  paired differences for calibrated versus rule and rule versus mean both with
  independent selection and at the same rule checkpoint. Resample the 256 test
  events with replacement 4,000 times (NumPy default_rng seed 20261230), pooling
  counts anew. Report percentile 2.5 and 97.5 bounds. These intervals condition
  on each trained system and test sampling scheme. They omit training and
  calibration uncertainty and possible dependence between events. Keep the
  per-event counts and squared errors to pair independently with rain-01.
* Bound the architecture audit to component counts in pinned upstream code,
  the seven-output projection, the depth change suggested by Table 9 and the
  first decoder self-attention choice. No training of alternative architectures.
