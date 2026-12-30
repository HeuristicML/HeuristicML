# D037 · Tuning a decision and fitting a prediction

We accepted the selection of global cutoffs for the six published CSI decisions. The author compared pooled CSI over grids of cutoffs on transported intensities and probabilities. These choices govern when the program acts on an existing statistic or a refitted classifier. Compare [decision threshold tuning](https://scikit-learn.org/1.5/modules/classification_threshold.html). Reporting performance on the labels used for calibration gives an in-sample diagnostic.

One program also grouped the development targets by an earlier prediction and calculated mean target intensity per group. In the selected source, two rounded means became the predictions themselves. It did not rebuild this mapping during independent evaluation. The alternative interpretation treats the two numbers as quantizer settings. The fitting objective, exact transfer of the values and role as predictions led us to treat this as a fitted regression component, similar to a [regression leaf mean](https://scikit-learn.org/1.5/modules/tree.html#regression-criteria).

The replacement of 16 with 41 and 74 with 92 keeps each value within its threshold band. We checked all 64 combinations of the six masks. All 384 binary decisions were unchanged. For fixed masks the change can affect mean squared error and leaves CSI-M unchanged. The [method review](../docs/ELIGIBILITY.md) covers the submitted program as a whole. The excluded score remains in the [catalogue](../trials/README.md).

A separate program used labels from a diagnostic set to estimate cell probabilities and then measured the decisions on the same set. We treat that comparison as in-sample. Its ordinary independent fit reconstructs the probability tables on the training data.
