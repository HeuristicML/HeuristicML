# Programs and results

**36 of 36 attempts recorded · 34 programs delivered · 32 numeric grades · 26 qualifying grades**

Each row pairs two independent starts. Follow a grade to the native metrics, a program to its frozen files, or a receipt to its method review, selection history and usage. An excluded grade stays visible. Only two qualifying grades earn a mean. Failure never counts as a numerical zero.

[Protocol](../suites/ml-classics/METHODS.md) · [Review criteria](../docs/ELIGIBILITY.md) · [Development costs](../research/studies/authoring/README.md) · [Full precision CSV](../suites/ml-classics/results.csv) · [Verify a program](../docs/VERIFY.md)

[IWSLT14](#iwslt14) · [SEVIR](#sevir) · [Flickr8k](#flickr8k) · [Libri2Mix](#libri2mix) · [VOC 2007](#voc-2007) · [enwik8](#enwik8)

## IWSLT14

**BLEU ↑** · [Task and control](../tasks/translation/README.md) · Control 24.82 · [Prompt](../suites/ml-classics/prompts/translation.md)

| Author | Start 1 | Start 2 | Qualified | Mean |
|---|---:|---:|---:|---:|
| GPT-6.3 Astra | [32.97](astra-translation-1/metrics.json) (excluded) | [32.74](astra-translation-2/metrics.json) (disputed) | 0/2 | — |
| Claude Opus 5.6 | [31.89](opus-translation-1/metrics.json) (excluded) | [30.22](opus-translation-2/metrics.json) (excluded) | 0/2 | — |
| Gemini 4 Carbon | [28.97](carbon-translation-1/metrics.json) | [28.89](carbon-translation-2/metrics.json) | 2/2 | 28.93 |

**GPT-6.3 Astra · 1** · [Program](astra-translation-1/solution/) · [Receipt](astra-translation-1/receipt.json) · USD 37.59 · 1,004.0 s replay

A phrase translator learns alignments, compound splits, word classes and forests for contextual word choice and ordering. It pools up to 280 candidates from each decoding direction and selects translations using n-gram agreement and a corpus length estimate. **Excluded.** The submitted decoder carries two 47-coefficient ranking vectors fitted to development references. Both match the earlier calibration output and score candidates without refitting.

**GPT-6.3 Astra · 2** · [Program](astra-translation-2/solution/) · [Receipt](astra-translation-2/receipt.json) · USD 24.35 · 638.4 s replay

Two passes of word alignment and bagged trees guide German phrase segmentation, ordering and lexical choice. A beam decoder proposes English translations and reranks them using bilingual n-grams, candidate agreement and similar training sentence pairs. **Disputed.** The author reported calibrating ranking weights on development labels. The submitted decoder uses fixed weights. Manual revisions leave uncertainty about which fitted coefficients survived in the final ranking model.

**Claude Opus 5.6 · 1** · [Program](opus-translation-1/solution/) · [Receipt](opus-translation-1/receipt.json) · USD 15.54 + 2.27 held · 774.8 s replay

The program combines two HMM word alignments to learn German–English phrase translations. It uses ridge regression for lexical choice, bagged trees for word order and cube-pruned beam search with word, class and bilingual n-gram scores. **Excluded.** The submitted decoder loads a ranking vector fitted on two held-out training blocks. The program copies the tuned coefficients into the submission and uses them without refitting.

**Claude Opus 5.6 · 2** · [Program](opus-translation-2/solution/) · [Receipt](opus-translation-2/receipt.json) · USD 17.25 · 958.6 s replay

Up to six phrase-based translators use different German segmentations, word orders and decoding directions. They learn HMM alignments and bagged reordering trees, then combine candidate translations using n-gram agreement and forward and reverse language models. **Excluded.** Six decoder configurations and a system combiner retain ranking weights fitted on training holdouts. The submitted program loads the fitted values without re-estimating them.

**Gemini 4 Carbon · 1** · [Program](carbon-translation-1/solution/) · [Receipt](carbon-translation-1/receipt.json) · USD 7.92 · 1,774.6 s replay

The program learns contiguous and one-gap German phrases from bidirectional HMM alignments. A stack beam decoder scores English candidates using word, class and bilingual n-grams with 23 feature weights tuned by discrete BLEU search.

**Gemini 4 Carbon · 2** · [Program](carbon-translation-2/solution/) · [Receipt](carbon-translation-2/receipt.json) · USD 11.33 · 1,225.2 s replay

A phrase translator combines contiguous and one-gap rules from HMM alignments with bilingual and bidirectional word and class n-grams. Beam search generates English candidates, with optional minimum Bayes risk selection calibrated on development translations.

## SEVIR

**CSI-M ↑** · [Task and control](../tasks/rain/README.md) · Control 0.34961 · [Prompt](../suites/ml-classics/prompts/rain.md)

| Author | Start 1 | Start 2 | Qualified | Mean |
|---|---:|---:|---:|---:|
| GPT-6.3 Astra | [0.45517](astra-rain-1/metrics.json) | [0.45263](astra-rain-2/metrics.json) | 2/2 | 0.45390 |
| Claude Opus 5.6 | [0.44207](opus-rain-1/metrics.json) | [0.44433](opus-rain-2/metrics.json) | 2/2 | 0.44320 |
| Gemini 4 Carbon | [0.42846](carbon-rain-1/metrics.json) | [0.43657](carbon-rain-2/metrics.json) | 2/2 | 0.43252 |

**GPT-6.3 Astra · 1** · [Program](astra-rain-1/solution/) · [Receipt](astra-rain-1/receipt.json) · USD 18.08 + 2.89 held · 1,971.0 s replay

Block correlations and storm peak tracks feed two local ridge models and a joint bagged forest for VIL and six exceedance probabilities. Each history adjusts its CSI cutoffs using recent and forecast echo coverage.

**GPT-6.3 Astra · 2** · [Program](astra-rain-2/solution/) · [Receipt](astra-rain-2/receipt.json) · USD 32.50 · 1,512.9 s replay

The program learns motion from matched radar displacements and predicts VIL and six exceedance probabilities with local ridge regression and a 112-tree forest. It smooths the blended probabilities along forecast trajectories before applying lead-specific cutoffs.

**Claude Opus 5.6 · 1** · [Program](opus-rain-1/solution/) · [Receipt](opus-rain-1/receipt.json) · USD 15.66 · 1,611.3 s replay

Three block-matched trajectories supply motion, echo and ridge features to a separate forest for each lead. The program uses out-of-bag probability histograms to pick CSI cutoffs and clips an intensity estimate to the selected bin.

**Claude Opus 5.6 · 2** · [Program](opus-rain-2/solution/) · [Receipt](opus-rain-2/receipt.json) · USD 13.94 · 2,487.5 s replay

The program searches for storm motion and traces radar features along several parcel trajectories. Per lead, it bags impurity trees by event, jointly fits each forest’s leaf values by ridge regression and thresholds smoothed exceedance probabilities.

**Gemini 4 Carbon · 1** · [Program](carbon-rain-1/solution/) · [Receipt](carbon-rain-1/receipt.json) · USD 6.99 · 1,504.9 s replay

The program traces radar echoes along three motion fields and predicts VIL and six threshold exceedances with three ridge fits, Extra Trees and a random forest. A linear blend and monotone calibration turn those predictions into lead-specific CSI decisions.

**Gemini 4 Carbon · 2** · [Program](carbon-rain-2/solution/) · [Receipt](carbon-rain-2/receipt.json) · USD 7.80 · 892.5 s replay

The program combines three motion fields and perturbed trajectories to build multiscale radar features. It selects among 12 ridge fits for six exceedance probabilities, smooths them and clips a VIL estimate to the chosen intensity bin.

## Flickr8k

**Mean recall (%) ↑** · [Task and control](../tasks/vision/README.md) · Control 11.74 · [Prompt](../suites/ml-classics/prompts/vision.md)

| Author | Start 1 | Start 2 | Qualified | Mean |
|---|---:|---:|---:|---:|
| GPT-6.3 Astra | [47.85](astra-vision-1/metrics.json) | [49.05](astra-vision-2/metrics.json) | 2/2 | 48.45 |
| Claude Opus 5.6 | [47.31](opus-vision-1/metrics.json) | [41.63](opus-vision-2/metrics.json) | 2/2 | 44.47 |
| Gemini 4 Carbon | [28.49](carbon-vision-1/metrics.json) | [31.88](carbon-vision-2/metrics.json) | 2/2 | 30.18 |

**GPT-6.3 Astra · 1** · [Program](astra-vision-1/solution/) · [Receipt](astra-vision-1/receipt.json) · USD 13.95 · 2,480.3 s replay

Kernel CCA aligns spatial Fisher vectors with stem and character features. Randomized trees estimate which captions describe the same image, then sampled groups of five and Gaussian discriminant scores help rank matches in both directions.

**GPT-6.3 Astra · 2** · [Program](astra-vision-2/solution/) · [Receipt](astra-vision-2/receipt.json) · USD 16.38 · 2,014.9 s replay

Kernel CCA aligns Fisher image features with empirical caption terms. Cross-fitted ExtraTrees and a Gaussian discriminant estimate match evidence, with optional sampling of five-caption groups and discrete rank refinement.

**Claude Opus 5.6 · 1** · [Program](opus-vision-1/solution/) · [Receipt](opus-vision-1/receipt.json) · USD 12.09 · 1,831.3 s replay

Kernel ridge regression predicts five caption representations from image patch statistics. A random forest combines those scores with balanced assignments sampled by Metropolis swaps, then a discrete search reconciles both ranking directions.

**Claude Opus 5.6 · 2** · [Program](opus-vision-2/solution/) · [Receipt](opus-vision-2/receipt.json) · USD 12.43 · 1,851.9 s replay

Kernel ridge regression connects spatial Fisher vectors to caption spaces learned from word and character counts. The program balances gallery scores, samples five-caption assignments by pair swaps and searches discrete thresholds to reconcile both rankings.

**Gemini 4 Carbon · 1** · [Program](carbon-vision-1/solution/) · [Receipt](carbon-vision-1/receipt.json) · USD 8.05 + 1.61 held · 812.6 s replay

Kernel CCA and ridge regression align spatial Fisher vectors of color patches and RootSIFT with caption n-grams. A single caption-neighbor expansion and five separate assignments rerank image-caption matches across the gallery. A later provider refusal left the earlier nomination in place.

**Gemini 4 Carbon · 2** · [Program](carbon-vision-2/solution/) · [Receipt](carbon-vision-2/receipt.json) · USD 8.53 · 894.7 s replay

Kernel ridge and canonical correlation combine saliency crops, spatial Fisher vectors and caption n-grams. A single pass of caption-neighbor scoring and greedy diversification reduce duplicate choices within column rank bounds.

## Libri2Mix

**SI-SDRi (dB) ↑** · [Task and control](../tasks/speech/README.md) · Control 1.453 · [Prompt](../suites/ml-classics/prompts/speech.md)

| Author | Start 1 | Start 2 | Qualified | Mean |
|---|---:|---:|---:|---:|
| GPT-6.3 Astra | [10.391](astra-speech-1/metrics.json) (excluded) | [9.957](astra-speech-2/metrics.json) | 1/2 | — |
| Claude Opus 5.6 | [4.861](opus-speech-1/metrics.json) | [6.494](opus-speech-2/metrics.json) (excluded) | 1/2 | — |
| Gemini 4 Carbon | [3.408](carbon-speech-1/metrics.json) | [3.286](carbon-speech-2/metrics.json) | 2/2 | 3.347 |

**GPT-6.3 Astra · 1** · [Program](astra-speech-1/solution/) · [Receipt](astra-speech-1/receipt.json) · USD 19.22 · 2,379.1 s replay

Regression forests and Viterbi decoding track pitch pairs and estimate local spectral masks. A binary Markov chain and spectral partition align the speakers before forests estimate complex masks on multiple sampling grids. **Excluded.** The final waveform combiner retains a simplified version of a regression fitted on development references. The author adjusted its five coefficients before submission. The program does not fit the combiner again.

**GPT-6.3 Astra · 2** · [Program](astra-speech-2/solution/) · [Receipt](astra-speech-2/receipt.json) · USD 34.61 · 1,830.7 s replay

Subsampled regression forests link spectral peaks to per-frame anchors and estimate complex masks. Spectral grouping, Gaussian mixture fitting and pitch tracking guide reconstruction, followed by calibration and alignment across three versions of each waveform.

**Claude Opus 5.6 · 1** · [Program](opus-speech-1/solution/) · [Receipt](opus-speech-1/receipt.json) · USD 14.04 + 2.10 held · 2,746.3 s replay

Kernel ridge regression estimates two speaker profiles from pitch and spectrum statistics. Up to four bagged forest stages predict phase-sensitive masks, with the fourth using a factorial hidden Markov model over a clean-speech codebook.

**Claude Opus 5.6 · 2** · [Program](opus-speech-2/solution/) · [Receipt](opus-speech-2/receipt.json) · USD 16.63 + 4.92 held · 3,152.4 s replay

Factorial Viterbi tracks two pitches using learned harmonic templates and activity penalties. Speaker factors and bagged forests group segments and refine time-frequency masks, then the program averages aligned estimates from shifted windows. **Excluded.** Step 9 repeatedly adjusted two continuous Viterbi activity penalties using a rescaled subgradient of the decoded versus reference path score gap, a first-order fit under D017.

**Gemini 4 Carbon · 1** · [Program](carbon-speech-1/solution/) · [Receipt](carbon-speech-1/receipt.json) · USD 9.16 · 570.1 s replay

Bagged trees estimate which pitch tracks belong to the same speaker using cepstral, pitch and overlap cues. Binary graph partitioning groups the tracks, then direct solves fit 32 frequency-band masks and a forest calibrates the separation strength.

**Gemini 4 Carbon · 2** · [Program](carbon-speech-2/solution/) · [Receipt](carbon-speech-2/receipt.json) · USD 12.06 · 765.1 s replay

The program groups pitch tracks using speaker templates, randomized trees and a signed graph, then tracks each speaker with Viterbi decoding. Two bandwise ridge fits estimate phase-sensitive masks on 64 ms and 80 ms windows.

## VOC 2007

**mAP (%) ↑** · [Task and control](../tasks/detection/README.md) · Control 8.69 · [Prompt](../suites/ml-classics/prompts/detection.md)

| Author | Start 1 | Start 2 | Qualified | Mean |
|---|---:|---:|---:|---:|
| GPT-6.3 Astra | [50.61](astra-detection-1/metrics.json) | [49.13](astra-detection-2/metrics.json) | 2/2 | 49.87 |
| Claude Opus 5.6 | [44.71](opus-detection-1/metrics.json) | [46.55](opus-detection-2/metrics.json) | 2/2 | 45.63 |
| Gemini 4 Carbon | [Out of memory](carbon-detection-1/receipt.json) | [Out of memory](carbon-detection-2/receipt.json) | 0/2 | — |

**GPT-6.3 Astra · 1** · [Program](astra-detection-1/solution/) · [Receipt](astra-detection-1/receipt.json) · USD 19.07 · 2,777.6 s replay

The detector ranks superpixel and edge proposals with randomized trees and fits ridge classifiers on Fisher vectors and oriented gradients. It mines hard negatives with held-out training folds, rescoring selected windows after warping and voting on box coordinates.

**GPT-6.3 Astra · 2** · [Program](astra-detection-2/solution/) · [Receipt](astra-detection-2/receipt.json) · USD 20.48 + 7.11 held · 2,508.1 s replay

The detector combines sliding HOG templates, contour proposals, Fisher vectors and shape kernels. Image-subsampled forests rank regions and calibrate voted detections, with an optional ExtraTrees regressor adjusting box edges.

**Claude Opus 5.6 · 1** · [Program](opus-detection-1/solution/) · [Receipt](opus-detection-1/receipt.json) · USD 13.04 · 2,926.3 s replay

A selective-search detector ranks windows with gradient and color templates, then scores Fisher vectors and scene context using ridge regression with hard-negative mining. It refines and combines overlapping boxes by regression and weighted voting.

**Claude Opus 5.6 · 2** · [Program](opus-detection-2/solution/) · [Receipt](opus-detection-2/receipt.json) · USD 12.49 + 1.70 held · 2,776.0 s replay

The detector scores selective-search windows with Fisher vectors, oriented gradients and ridge models for classes and clustered views. Shared and class-specific randomized trees combine these predictions with image context before box voting.

**Gemini 4 Carbon · 1** · [Program](carbon-detection-1/solution/) · [Receipt](carbon-detection-1/receipt.json) · USD 15.55 · 615.8 s replay

The detector scores graph-based regions and edge proposals using gradient and color templates, scene-level kernel ridge and class-specific weighted ridge. It mines hard negatives, regresses box offsets, then combines overlapping detections by voting. The independent replay returned no grade.

**Gemini 4 Carbon · 2** · [Program](carbon-detection-2/solution/) · [Receipt](carbon-detection-2/receipt.json) · USD 7.95 · 1,053.6 s replay

The detector scores graph-based proposals with oriented gradients, Fisher vectors and a color table learned from masks and boxes. Ridge models and randomized trees combine region and scene evidence before box voting. The independent replay returned no grade.

## enwik8

**Bits per byte ↓** · [Task and control](../tasks/compression/README.md) · Control 1.986532 · [Prompt](../suites/ml-classics/prompts/compression.md)

| Author | Start 1 | Start 2 | Qualified | Mean |
|---|---:|---:|---:|---:|
| GPT-6.3 Astra | [1.302348](astra-compression-1/metrics.json) | [1.237758](astra-compression-2/metrics.json) | 2/2 | 1.270053 |
| Claude Opus 5.6 | [Refusal](opus-compression-1/receipt.json) | [Refusal](opus-compression-2/receipt.json) | 0/2 | — |
| Gemini 4 Carbon | [1.908164](carbon-compression-1/metrics.json) | [1.594737](carbon-compression-2/metrics.json) | 2/2 | 1.751450 |

**GPT-6.3 Astra · 1** · [Program](astra-compression-1/solution/) · [Receipt](astra-compression-1/receipt.json) · USD 24.37 · 3,952.3 s replay

A binary arithmetic coder predicts each bit from hashed byte histories, repeated words, past matches and an order-11 PPM model. It combines these features by stratified logistic regression fitted with block Pólya–Gamma EM and direct Cholesky solves, followed by count calibration.

**GPT-6.3 Astra · 2** · [Program](astra-compression-2/solution/) · [Receipt](astra-compression-2/receipt.json) · USD 29.98 · 3,468.8 s replay

A binary arithmetic coder predicts token bits using two suffix automata, hashed histories, nearby matches and spelling caches. It combines them with a logistic model fitted by block Pólya–Gamma EM, five-state Bayesian effects and count calibration.

**Claude Opus 5.6 · 1** · [Receipt](opus-compression-1/receipt.json) · USD 1.02

No successful nomination was available when development stopped.

**Claude Opus 5.6 · 2** · [Receipt](opus-compression-2/receipt.json) · USD 1.51

No successful nomination was available when development stopped.

**Gemini 4 Carbon · 1** · [Program](carbon-compression-1/solution/) · [Receipt](carbon-compression-1/receipt.json) · USD 8.88 + 1.57 held · 3,064.6 s replay

A byte range coder combines multi-order prediction by partial matching with long exact matches from the decoded prefix. Symbol counts, escape frequencies and match hit rates adapt after each byte. A later provider refusal left the earlier nomination in place.

**Gemini 4 Carbon · 2** · [Program](carbon-compression-2/solution/) · [Receipt](carbon-compression-2/receipt.json) · USD 15.61 + 1.62 held · 4,832.4 s replay

A range coder predicts the next byte with three PPM models, a past-match model and three geometric pools incorporating word and spectral contexts. A hidden Markov filter mixes these seven predictions at three switching rates. A later provider refusal left the earlier nomination in place.

## Reading the records

USD amounts estimate API usage at the recorded rates. Holds represent unresolved requests. Replay seconds cover the solution, including both compression stages where applicable. The judge runs separately. The listed methods summarize operator review of the executed trajectory. Read the receipt for details and limitations. Some programs adapt their work to elapsed time, so a slower machine may change the predictions.

The [index generator](../research/studies/authoring/catalogue.py) reads the same receipts as the [comparison table](../suites/ml-classics/results.json).
