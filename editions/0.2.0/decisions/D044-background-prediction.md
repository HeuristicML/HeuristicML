# D044 · A background intensity selected on a grid

30 December 2026 · ML Classics 0.2.0 · Method review

**Decision.** Exclude one radar attempt from qualifying scores. Keep the selected source, the first evaluation, its independent replay and the cost. The [submission rule](../suites/ml-classics/participant.md#development-and-delivery) allows hyperparameters and requires the program to rebuild trained components. As in [D037](D037-radar-calibration.md), we distinguish a threshold for taking an action from a fitted value that directly predicts the target.

**Evidence.** In step 54 the author fixed the six masks and all positive predictions on 32 development windows. Only pixels passing none of the masks changed. Assigning this group the constant 4 gave the lowest mean squared error among 0, 2, 3, 4 and 8. Each value stayed below the lowest CSI threshold of 16.

For fixed masks the loss as a function of the background value b equals a constant plus p × (b − μ)² / 255², where p is the fraction of pixels in that group and μ is its mean target. The finite search therefore fits the group prediction to the nearest available level. The ten triples of reported losses each imply a continuous optimum between 3.96 and 3.97, allowing for rounding. This is our check. The author did not need to compute the mean. Compare the [squared-error prediction in a regression leaf](https://scikit-learn.org/1.5/modules/tree.html#regression-criteria).

Step 61 introduced 4 for the same output role and cited mean squared error in the code. The source selected in step 65 rebuilds the weights, spatial transformations and decision cutoffs. It still emits the fixed 4 whenever no mask passes. The later calibration can change which pixels enter the group. The losses in step 54 describe the earlier masks only. The evidence supports transfer of this one value. It does not establish how the remaining six intensities were chosen.

**Alternative.** The author described the levels as heuristic. A coarse grid of five values could be an ordinary quantizer choice. We infer transfer from the specific loss comparison, unique winner, subsequent assignment and unchanged prediction role. A shared constant alone would be insufficient. [Decision threshold tuning](https://scikit-learn.org/1.5/modules/classification_threshold.html) selects when an existing statistic triggers a prediction. In this sweep the selected number is the prediction itself. The [distinction between search and the fitted component](D034-compression-artifacts.md) applies even when the component has one parameter and affects only a secondary metric.

**Revisit** if evidence shows independent selection of the value, actual re-estimation during evaluation or a future protocol expressly permits carrying fitted output levels between runs.
