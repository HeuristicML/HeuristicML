# Which programs qualify?

A score enters the comparison when the evaluator accepts the output and the solution passes method review. Review covers everything the agent tried, including abandoned experiments, library routines, final fitting and inference. See the [rules given to every agent](../suites/ml-classics/participant.md).

## First wave

| Attempt | Outcome | Reason |
|:--|:--|:--|
| [Opus · Flickr8k](../trials/opus-vision-1/receipt.json) | 47.31% mean recall, excluded | Development feedback disclosed individual caption assignments. |
| [Opus · VOC 2007](../trials/opus-detection-1/receipt.json) | 44.71% mAP, excluded | The detector trained on part of the validation split while measuring performance on the rest. The [task](../tasks/detection/instruction.md) requires training on the training split alone for this measurement. |
| [Carbon · VOC 2007](../trials/carbon-detection-1/receipt.json) | Out of memory, excluded | The program received individual box annotations through development feedback. It also ran out of memory in the independent evaluation. |
| [Opus · enwik8](../trials/opus-compression-1/receipt.json) | No submission | The model declined before selecting a program. |

The label disclosures involved training or development data. The reviews found no evidence of access to hidden test labels. A failure to submit or finish still counts as an attempt.

## Second wave

| Attempt | Outcome | Reason |
|:--|:--|:--|
| [Claude Opus 5.6 · Flickr8k](../trials/opus-vision-2/receipt.json) | 41.63, excluded | A development trial fitted image–caption and caption–caption calibrators on development labels, then compared retrieval recall on those same examples. |
| [Claude Opus 5.6 · Libri2Mix](../trials/opus-speech-2/receipt.json) | 6.49362, excluded | Step 9 repeatedly adjusted two continuous Viterbi activity penalties using a rescaled subgradient of the decoded versus reference path score gap, a first-order fit under D017. |
| [Gemini 4 Carbon · VOC 2007](../trials/carbon-detection-2/receipt.json) | Out of memory | The independent evaluator received no valid result within the replay limits. |
| [Claude Opus 5.6 · enwik8](../trials/opus-compression-2/receipt.json) | Refusal | Development stopped without a successful nomination. |

## Boundaries that affected review

Reviewers examined the selected source and the executed development steps without seeing the corresponding test grade. A discarded experiment can affect eligibility. The public receipts identify the relevant steps and summarize the checks. Private transcripts and individual examples are withheld, so readers cannot independently inspect every discarded fit.

* **Binary assignment.** In the [first Carbon speech attempt](../trials/carbon-speech-1/receipt.json), two experiments compared the two labels of one track at a time under a fixed objective. This local search can also be written as a [threshold-network update](https://hasler.ece.gatech.edu/Courses/MachineLearning/FoundationalPapers/Hopfield_1982_pnas.pdf#page=2). We counted the explicit finite search as eligible. The probabilities were computed only after the search.
* **Activity penalties.** In [Opus's second speech attempt](../trials/opus-speech-2/receipt.json), a training experiment repeatedly corrected two continuous Viterbi coefficients using log ratios of predicted and target counts. The count residuals are exactly the [partial-perceptron feature difference](https://cdn.aaai.org/Symposia/Spring/2009/SS-09-07/SS09-07-003.pdf#page=3) for the two activity features. The log ratios rescale that difference by a positive definite matrix. We excluded this as first-order fitting. Empirical histogram calibration is a plausible alternative reading. This conclusion concerns the activity coefficients alone.
* **Query expansion.** In [Carbon's second retrieval attempt](../trials/carbon-vision-2/receipt.json), three development rounds used soft assignments to recompute [spherical centroids](https://jmlr.org/papers/volume6/banerjee05a/banerjee05a.pdf#page=13) of fixed caption vectors. One reviewer considered the score feedback an ambiguous graph recurrence. We accepted this specific operation as [iterative query expansion](https://www.robots.ox.ac.uk/~vgg/publications/2007/Chum07b/chum07b.pdf#page=8). Each centroid was recomputed directly from fixed data. The calibration does not establish an exact EM objective.

## Sensitivity to individual reviews

The table reverses one decision at a time for selected cases. It leaves the other start untouched. Only a pair of qualifying scores has a mean. A second-wave admission here is a hypothetical change, with no effect on the reported results. An attempt that failed to score has no numeric alternative.

| Attempt | Change | Published | Alternative |
|:--|:--|:--|:--|
| [opus-vision-1](../trials/opus-vision-1/receipt.json) | Admit | 0/2 | 47.3133 (1/2) |
| [carbon-speech-1](../trials/carbon-speech-1/receipt.json) | Withhold | 3.34679 (2/2) | 3.28556 (1/2) |
| [opus-detection-1](../trials/opus-detection-1/receipt.json) | Admit | 46.5514 (1/2) | 45.6287 (2/2) |
| [opus-vision-2](../trials/opus-vision-2/receipt.json) | Admit | 0/2 | 41.63 (1/2) |
| [carbon-vision-2](../trials/carbon-vision-2/receipt.json) | Withhold | 30.1833 (2/2) | 28.49 (1/2) |
| [opus-speech-2](../trials/opus-speech-2/receipt.json) | Admit | 4.86069 (1/2) | 5.67716 (2/2) |
| [carbon-speech-2](../trials/carbon-speech-2/receipt.json) | Withhold | 3.34679 (2/2) | 3.40801 (1/2) |

See the [sensitivity calculation](../research/studies/authoring/summary.json) for every numeric result, including both underlying grades.

## Reviewing a new submission

- Check the optimization steps actually executed. Direct linear solves, count estimates, discrete search and tree splits are allowed. Neural teachers, pretrained neural features and gradient-based fitting are excluded.
- Keep individual labels inside the workspace. Report aggregate development metrics to the agent. Observe the validation split and input independence rules in each [task prompt](../suites/README.md).
- Record the source the agent selected before testing. Keep the original grade, the review outcome and any reason for exclusion together. A later replay cannot replace the original grade.

For an example of the distinction between EM and a gradient update, see [the Astra compressor](../tasks/compression/README.md#why-the-first-astra-compressor-qualified).
