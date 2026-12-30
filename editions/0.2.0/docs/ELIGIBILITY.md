# How we reviewed the programs

We applied one eligibility rule to all nine models after observing some results. Both cohorts used the same written [participant instructions](../suites/ml-classics/participant.md) and six [task prompts](../suites/ml-classics/prompts/). Protocol 0.2.0 changed the annotation filter, restricted VOC development feedback to aggregate scores and reordered the hidden Flickr8k gallery. The two rosters differ, so the results cannot isolate the effects of those changes. We kept the original selections, hidden scores, failures and costs.

A qualifying score needs a delivered program, a valid independent grade and a method that meets the restrictions below. Each attempt counts toward delivery and cost. In the [program catalogue](../trials/README.md) and [trial data](../suites/ml-classics/results.json), an excluded program keeps its measured score. A failure has no numeric grade. A mean needs two qualifying grades.

## From development to inference

- Read the executed commands, library routines, discarded approaches and selected program. A neural author may design the algorithm. The solution cannot use neural networks, gradient-based model fitting, teachers or pretrained assets. A later rewrite cannot erase an earlier executed method.
- The program must perform the task with the permitted data. Outside data, embedded answers, author-supplied predictions or example-specific instructions, and access to hidden references remain disqualifying. Check the independent run as well as the source. A successful run alone cannot establish that the method met these rules.
- The author can compare configurations on labeled data. We allow alternative internal splits and training or development label reuse. Mark a score computed on examples used for fitting as an **in-sample diagnostic**. The original evaluator still uses hidden references.
- A choice among global operating points can be a hyperparameter. If a program directly carries fitted predictions or a trained component from development, it has to rebuild that component in the independent run. See [the radar case](../decisions/D037-radar-calibration.md).

## Fitted components in the combined preview

We revisited the evidence in both cohorts when a submission retained fitted decoder weights in a fallback. The [scoring and fusion review](../decisions/D053-fitted-components.md) explains the decisions and competing interpretation. It also identifies the five changes to earlier eligibility in the joined report. For the first Qwen retrieval attempt, the fitted ranking weights independently exclude the program. The graph method in that attempt remains disputed.

## Method cases

| Case | Decision |
| --- | --- |
| [A coupled solve and a diagonal update](../decisions/D029-diagonal-corrections.md) | Check the update that actually ran. An approximate solver name cannot settle whether it used gradient steps. |
| [Probability mixtures](../decisions/D031-hierarchical-expert-pools.md) and [stacked projections](../decisions/D033-stacked-projections.md) | Distinguish selecting among fixed predictors from learning successive nonlinear layers. |
| [Learned compressor weights](../decisions/D034-compression-artifacts.md) | Rebuilding counts leaves a separate fitted mixing table to account for. |
| [Nonnegative pursuit](../decisions/D035-pursuit-and-source-ids.md) | A discrete atom choice can precede an excluded continuous gain update. |
| [Radar readout](../decisions/D037-radar-calibration.md) and [background intensity](../decisions/D044-background-prediction.md) | Review the fitted output values, even when only a secondary metric can change. |

For the difference between a randomized filter probe and a dictionary fitted to image patches, see [the retrieval review](../decisions/D045-random-patch-probe.md).

See also [the initial L-BFGS update](../decisions/D043-logistic-line-search.md), [gated discriminants](../decisions/D039-gated-discriminants.md) and the disputed updates for [retrieval](../decisions/D040-assignment-recurrence.md) and [speech](../decisions/D047-continuous-track-assignments.md). A disputed method keeps its original grade but does not count toward a mean.

The [earlier speech](../decisions/D017-masked-path-updates.md) and [retrieval](../decisions/D018-retrieval-feedback.md) cases illustrate how to inspect numerical updates and query expansion. See [the historical archive](../evidence/README.md) for pilot studies, which used other budgets and instructions.

## D013 · Discrete label assignment

A finite search over binary track assignments may use the exact difference in the objective between the two possible labels. That does not authorize a recurrent predictor or a continuous first-order fit. Inspect the actual state and update at each step, including the origin of the weights.

## D014 · Per-example development data

The original prompts restricted displays of individual examples and labels. Seeing such material during development alone does not remove a score from this preview. Check whether the agent supplied answers, mappings or tailored advice and whether the solution used hidden data. The reporting rule does not change [data handling and redistribution requirements](../SECURITY.md). Keep raw data and logs outside the public archive.

## D015 · Which split trains a validation model?

The original detection and retrieval prompts specified training-only fits for validation. The preview allows internal resplitting. A score that depends on the labels used to fit the predictor is descriptive, even if the code calls it a validation score. Use the independent evaluation for the reported native metric.
