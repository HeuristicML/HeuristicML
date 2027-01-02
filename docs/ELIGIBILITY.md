# Which programs qualify?

**93 of 108 attempts qualify for comparison in the December preview.** The first cohort contributes 31 of 36 attempts and the second contributes 62 of 72. Across both cohorts, 99 attempts received numeric grades.

[All six tasks](../README.md#results) · [Individual grades](../trials/README.md) · [Original instructions](../suites/ml-classics/participant.md) · [Independent replay checks](../research/studies/authoring/ACCEPTANCE.md)

## How to read this preview

We assessed eligibility across both cohorts after grading. Every program keeps its original hidden-test result, selection and cost. The instructions the agents saw are unchanged. This table measures the programs they produced under those instructions. We have not tested how the agents would behave with different instructions.

We count a valid grade when the development history and submitted program meet the algorithm and evaluation restrictions. Neural networks, gradient-based fitting, outside training assets, embedded answers, use of hidden references and predictions supplied directly by the author remain disqualifying. Review covers discarded experiments as well as final fitting and inference.

We allow internal splits and label reuse on the training and development data. A score measured on examples that helped fit the model is an in-sample diagnostic. A development example appearing in author feedback alone does not invalidate an independent test grade. Data handling and redistribution restrictions still apply.

## What changed in the combined report

A program may retain parameters fitted on permitted data during the attempt. These include translation and retrieval weights, radar output levels, waveform mixing coefficients and compression tables. The original compression metric counts only the archive. The retrieval prompt allowed joint matching over the unlabeled gallery.

Inference on a fixed graph can refine a gallery assignment or separate pitch tracks in a mixture. Both qualify when the graph and operations implement statistical inference without a learned neural network. The restriction on gradient-based fitting still applies to all executed development methods.

Translation programs may also retain fallback weights. We applied this interpretation retrospectively after grades were available. All 17 measured translation scores count. The remaining attempt failed during execution. The original test-time instructions apply, including permission to choose a shared length penalty from unlabeled input segments.

The first [DeepSeek Flash speech program](../editions/0.2.0/trials/flash-speech-1/receipt.json) also qualifies after review. It used greedy matching pursuit on a fixed dictionary. Including its original 2.724 dB score brings the two-run mean to 2.937 dB. No grades changed.

The [earlier comparison](https://heuristicml.org/api/v1/snapshots/s-fabd70bccff7f28a2afec478) and [original reviews](https://github.com/HeuristicML/HeuristicML/blob/cf630d53b35ee2d80a1b1f7315b2dea4983e3e7a/docs/ELIGIBILITY.md) retain their original judgments. See the `changes` field in [the combined results](../results/snapshots/s-894ea56b63bd6af5c773a91e/results.json) for individual decisions. The [second cohort archive](../editions/0.2.0/docs/ELIGIBILITY.md) describes its original review.

The following wave counts cover the first three models.

## First wave

All 16 numeric grades qualify, including the [Astra waveform combiner](../trials/astra-speech-1/receipt.json). The first detector from Carbon exhausted memory. Opus stopped before selecting a compressor.

| Attempt | Original evaluation | Review |
|---|---:|---|
| [Opus · Flickr8k](../trials/opus-vision-1/receipt.json) | 47.31% mean recall | Included. The author saw individual training and development caption assignments. The hidden test assignments stayed private. |
| [Opus · VOC 2007](../trials/opus-detection-1/receipt.json) | 44.71% mAP | Included. The author fitted a reranker using some development images and evaluated on others. |
| [Carbon · VOC 2007](../trials/carbon-detection-1/receipt.json) | Out of memory | The program passed method review. The author saw individual development annotations. There is no score to include. |
| [Opus · enwik8](../trials/opus-compression-1/receipt.json) | No submission | The service returned a refusal before the first nomination. |

## Second wave

Fifteen of the 16 numeric grades qualify. The separate speech decision below still applies.

| Attempt | Original evaluation | Review |
|---|---:|---|
| [Opus · Flickr8k](../trials/opus-vision-2/receipt.json) | 41.63% mean recall | Included. An exploratory calibration reused development labels for evaluation. The selected program omitted that calibration. |
| [Opus · Libri2Mix](../trials/opus-speech-2/receipt.json) | 6.494 dB SI-SDR improvement | Excluded. Activity penalties were learned by first-order updates during fitting. |
| [Carbon · VOC 2007](../trials/carbon-detection-2/receipt.json) | Out of memory | The program passed method review and failed to complete the independent evaluation. |
| [Opus · enwik8](../trials/opus-compression-2/receipt.json) | No submission | The service returned a refusal before the first nomination. |

## Boundaries that affected review

The original reviewers inspected the actions and selected source without seeing the corresponding grade. We retained their evidence when applying the revised inclusion rule. The receipts summarize the findings. Individual examples and private transcripts remain with the evaluator.

* **Binary assignment.** In the [first Carbon speech attempt](../trials/carbon-speech-1/receipt.json), two experiments compared the two labels of one track at a time under a fixed objective. This local search can also be written as a [threshold-network update](https://hasler.ece.gatech.edu/Courses/MachineLearning/FoundationalPapers/Hopfield_1982_pnas.pdf#page=2). We counted the explicit finite search as eligible. The probabilities were computed only after the search.
* **Activity penalties.** In [Opus's second speech attempt](../trials/opus-speech-2/receipt.json), a training experiment repeatedly corrected two continuous Viterbi coefficients using log ratios of predicted and target counts. The count residuals are exactly the [partial-perceptron feature difference](https://cdn.aaai.org/Symposia/Spring/2009/SS-09-07/SS09-07-003.pdf#page=3) for the two activity features. The log ratios rescale that difference by a positive definite matrix. We excluded this as first-order fitting. Empirical histogram calibration is a plausible alternative reading. This conclusion concerns the activity coefficients alone.
* **Query expansion.** In [Carbon's second retrieval attempt](../trials/carbon-vision-2/receipt.json), three development rounds used soft assignments to recompute [spherical centroids](https://jmlr.org/papers/volume6/banerjee05a/banerjee05a.pdf#page=13) of fixed caption vectors. One reviewer considered the score feedback an ambiguous graph recurrence. We accepted this specific operation as [iterative query expansion](https://www.robots.ox.ac.uk/~vgg/publications/2007/Chum07b/chum07b.pdf#page=8). Each centroid was recomputed directly from fixed data. The calibration does not establish an exact EM objective.
