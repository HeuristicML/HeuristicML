# D017 · Fitting continuous path scores by a masked count correction

30 December 2026 · ML Classics v0.1 · Decided during development, before the affected program was closed or graded

**Decision.** Exclude the repeated fit of two activity coefficients described below under the [frozen first-order optimization rule](../suites/ml-classics/participant.md#method-rules). The author can estimate counts, run Viterbi, and use direct re-estimation. The issue is the repeated adjustment of the decoder's own continuous scoring coefficients using a rescaled subgradient of its decoded-versus-target score gap. This decision applies to the executed development operation, even if a later nomination removes it.

**Evidence.** An experiment ran on 120 labeled speech excerpts. It decoded a best path through pairs of pitch states, counted frames with zero, one or two active speakers and revised two penalties. It ran nine passes and saved the coefficients before each update, retaining eight updates. Its scoring rule adds $a_j=-6l_j$ to each frame with $j=1,2$ active speakers. Both the predicted counts $P_j$ and the target counts $T_j$ exclude the same low-energy frames. The targets are derived from the clean sources.

**Why the mask matters.** At the current pass, fix the decoded states outside the mask. The best full path remains a maximizer under that restriction. Compare its score to the score of the path with the target states inside the mask and the same fixed states outside. Both paths are feasible. Holding the other parameters fixed, each path's score is affine in the two coefficients. The [active affine function](https://web.stanford.edu/class/ee364b/lectures/subgradients_notes.pdf#page=7) gives a subgradient of the maximum. Subtracting the target-path coefficients gives $g_j=P_j-T_j$ for $j=1,2$. This is the masked feature difference in the [partial perceptron](https://cdn.aaai.org/Symposia/Spring/2009/SS-09-07/SS09-07-003.pdf#page=3), accumulated across examples.

Define $d_j=(\log(P_j+50)-\log(T_j+50))/(P_j-T_j)$, with $d_j=1/(T_j+50)$ at equality. All three values are positive. The three count discrepancies sum to zero. Substituting those identities into the observed log-ratio update gives

$$
\Delta a=-1.5s\left[\operatorname{diag}(d_1,d_2)+d_0\mathbf{1}\mathbf{1}^{\top}\right]g.
$$

The scale $s$ changes from 1 to 0.5. The bracketed matrix is positive definite. The updated parameters determine the next decoded path. This algebra uses the actual activity features and penalties. It does not require constructing an unrelated loss from an arbitrary change in parameters.

**Competing interpretation.** A reviewer initially favored empirical histogram matching. Count ratios also occur in [iterative scaling](https://aclanthology.org/W02-2018.pdf#page=2). Here the system uses hard predictions and repeatedly corrects the very coefficients whose feature differences appear in the update. Two independent reviews identified this equivalence. The original reviewer concurred after checking the mask. The reference path can change on each pass. We make no claim of one fixed loss for the entire training procedure. Separate pitch histograms use different conditional denominators and remain outside this finding.

**Revisit.** Preserve the raw outcome, cost and the effect of counting this method under the more permissive interpretation. Clarify hard-decoding corrections explicitly in a future prompt. Earlier empirical-count, EM and discrete-search precedents remain in force.
