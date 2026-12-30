# Which programs qualify?

**26 of 36 attempts qualify under protocol 0.1.0 in this combined preview.** All 32 numerical results remain available. Five are excluded and one is disputed. Two more programs ran out of memory. Two starts ended without a nomination.

[All six tasks](../README.md#results) · [Individual grades](../trials/README.md) · [Original instructions](../suites/ml-classics/participant.md) · [Independent replay checks](../research/studies/authoring/ACCEPTANCE.md)

## How to read this preview

We reassessed all 36 attempts after grading. Every program keeps its original hidden-test result, selection and cost. The instructions the agents saw are unchanged. This table measures the programs they produced under those instructions. We have not tested how the agents would behave with different instructions.

We count a valid grade when the development history and submitted program meet the algorithm and evaluation restrictions. Neural networks, gradient-based fitting, outside training assets, embedded answers, use of hidden references and predictions supplied directly by the author remain disqualifying. Review covers discarded experiments as well as final fitting and inference.

We allow internal splits and label reuse on the training and development data. A score measured on examples that helped fit the model is an in-sample diagnostic. A development example appearing in author feedback alone does not invalidate an independent test grade. Data handling and redistribution restrictions still apply.

## What changed in the combined report

The [36-attempt snapshot](https://github.com/HeuristicML/HeuristicML/tree/f61e0a97765cbce3a5a3f20ae0bb11a2b645cea5) counted 31 grades. Reviewing the additional programs prompted us to check both cohorts for fitted scoring components. The [common review](../editions/0.2.0/docs/ELIGIBILITY.md) explains the distinction between choosing settings and retaining a fitted predictor. This reassessment followed observation of results. It changed no program, native measurement, run status or charge.

- [astra-speech-1](../trials/astra-speech-1/receipt.json) · **Excluded**. The final waveform combiner retains a simplified version of a regression fitted on development references. The author adjusted its five coefficients before submission. The program does not fit the combiner again.
- [astra-translation-1](../trials/astra-translation-1/receipt.json) · **Excluded**. The submitted decoder carries two 47-coefficient ranking vectors fitted to development references. Both match the earlier calibration output and score candidates without refitting.
- [astra-translation-2](../trials/astra-translation-2/receipt.json) · **Disputed**. The author reported calibrating ranking weights on development labels. The submitted decoder uses fixed weights. Manual revisions leave uncertainty about which fitted coefficients survived in the final ranking model.
- [opus-translation-1](../trials/opus-translation-1/receipt.json) · **Excluded**. The submitted decoder loads a ranking vector fitted on two held-out training blocks. The program copies the tuned coefficients into the submission and uses them without refitting.
- [opus-translation-2](../trials/opus-translation-2/receipt.json) · **Excluded**. Six decoder configurations and a system combiner retain ranking weights fitted on training holdouts. The submitted program loads the fitted values without re-estimating them.

## First wave

Thirteen of the 16 numeric grades qualify. The two translation rankers and one waveform combiner listed above are excluded. The first detector from Carbon exhausted memory. Opus stopped before selecting a compressor.

| Attempt | Original evaluation | Review |
|---|---:|---|
| [Opus · Flickr8k](../trials/opus-vision-1/receipt.json) | 47.31% mean recall | Included. The author saw individual training and development caption assignments. The hidden test assignments stayed private. |
| [Opus · VOC 2007](../trials/opus-detection-1/receipt.json) | 44.71% mAP | Included. The author fitted a reranker using some development images and evaluated on others. |
| [Carbon · VOC 2007](../trials/carbon-detection-1/receipt.json) | Out of memory | The program passed method review. The author saw individual development annotations. There is no score to include. |
| [Opus · enwik8](../trials/opus-compression-1/receipt.json) | No submission | The service returned a refusal before the first nomination. |

## Second wave

Thirteen of the 16 numeric grades qualify. One translation ranker is excluded and a second remains disputed. The separate speech decision below still applies.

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
