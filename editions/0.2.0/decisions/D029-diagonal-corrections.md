# D029 · Simultaneous coordinate corrections in a coupled logistic fit

30 December 2026 · Accepted for review under protocol 0.2.0 · Before initial grading

**Choice.** The [participant rules](../suites/ml-classics/participant.md#method-rules) exclude iterative projected coordinate-gradient steps, including exact scalar steps. Apply this rule to a development fit that repeatedly updated all coordinates independently from their own score and local curvature on the same coupled objective. A subsequent repair cannot remove the executed experiment. Retain the official result and cost.

**Evidence.** One compression author replaced a direct ridge solve with what the author described as a joint logistic solve. Development step 25 successfully compiled that version. Step 26 explicitly turned it on, encoded a development subset, decoded a new file and completed the comparison. In each of three rounds the code cleared a matrix, filled its lower triangle, then copied the unfilled upper triangle over the lower. All mixed terms vanished. Terms involving different features matter here. The predictors share one fitted logit. With an intercept and eleven centered features the program applied

$$
\theta_i^{+}=\operatorname{clip}_{[-30,30]}\left(\theta_i-\frac{g_i}{H_{ii}+d_i}\right).
$$

Here $g_i$ is the logistic score of the negative log likelihood plus the ridge term, using the program's bounded logit. The denominator includes its logistic curvature and stabilizer. Each coordinate uses the same starting vector. The projection is in the iteration. Whether the bounds were reached was not logged. The compiled code also contained an unrelated indexing defect, so the successful invocation cannot certify individual machine instructions or the trajectory of every coefficient.

**Alternative.** This uses real second derivatives, and the iteration can be called diagonal approximate Newton. [Bian et al.](https://arxiv.org/pdf/1306.4080#page=5) describe parallel one-dimensional Newton directions. [Joshi and Boyd, sections 4.2–4.3](https://stanford.edu/~boyd/papers/pdf/slack_alloc.pdf#page=7) distinguish the diagonally scaled gradient direction from the joint Newton direction. Two independent reviews agreed that simultaneous execution still falls within this prompt's express coordinate restriction. The decision rests on the repeated independent corrections within a coupled objective. It does not prohibit curvature information, all logistic fits or a genuinely separable linear system.

**Scope and revisit.** Step 29 corrected the assignment. With the mixed terms intact, the joint Newton system is permissible on this issue. An earlier ordinary ridge fit and a latent-variable moment fit have different updates. Preserve the opposite reading in a one-decision sensitivity check if this is the only exclusion. A future protocol could resolve diagonal approximations and numerical projections explicitly before collecting attempts.
