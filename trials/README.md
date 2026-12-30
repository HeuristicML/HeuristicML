# Programs and results

**18 of 36 attempts recorded · 17 programs delivered · 16 numeric grades · 14 qualifying grades**

Wave 1 covers all 18 model–task pairs. The qualified fraction uses the one published start per pair. A qualifying result covers 1/2 of the planned starts. Follow a grade to the native metrics, a program to its frozen files, or a receipt to its method review, selection history and usage. An excluded grade stays visible. Only two qualifying grades earn a mean. Failure never counts as a numerical zero.

[Protocol](../suites/ml-classics/METHODS.md) · [Review criteria](../docs/ELIGIBILITY.md) · [Development costs](../research/studies/authoring/README.md) · [Full precision CSV](../suites/ml-classics/results.csv) · [Verify a program](../docs/VERIFY.md)

[IWSLT14](#iwslt14) · [SEVIR](#sevir) · [Flickr8k](#flickr8k) · [Libri2Mix](#libri2mix) · [VOC 2007](#voc-2007) · [enwik8](#enwik8)

## IWSLT14

**BLEU ↑** · [Task and control](../tasks/translation/README.md) · Control 24.82 · [Prompt](../suites/ml-classics/prompts/translation.md)

| Author | Start 1 | Qualified (published) |
|---|---:|---:|
| GPT-6.3 Astra | [32.97](astra-translation-1/metrics.json) | 1/1 |
| Claude Opus 5.6 | [31.89](opus-translation-1/metrics.json) | 1/1 |
| Gemini 4 Carbon | [28.97](carbon-translation-1/metrics.json) | 1/1 |

**GPT-6.3 Astra · 1** · [Program](astra-translation-1/solution/) · [Receipt](astra-translation-1/receipt.json) · USD 37.59 · 1,004.0 s replay

A phrase translator learns alignments, compound splits, word classes and forests for contextual word choice and ordering. It pools up to 280 candidates from each decoding direction and selects translations using n-gram agreement and a corpus length estimate.

**Claude Opus 5.6 · 1** · [Program](opus-translation-1/solution/) · [Receipt](opus-translation-1/receipt.json) · USD 15.54 + 2.27 held · 774.8 s replay

The program combines two HMM word alignments to learn German–English phrase translations. It uses ridge regression for lexical choice, bagged trees for word order and cube-pruned beam search with word, class and bilingual n-gram scores.

**Gemini 4 Carbon · 1** · [Program](carbon-translation-1/solution/) · [Receipt](carbon-translation-1/receipt.json) · USD 7.92 · 1,774.6 s replay

The program learns contiguous and one-gap German phrases from bidirectional HMM alignments. A stack beam decoder scores English candidates using word, class and bilingual n-grams with 23 feature weights tuned by discrete BLEU search.

## SEVIR

**CSI-M ↑** · [Task and control](../tasks/rain/README.md) · Control 0.34961 · [Prompt](../suites/ml-classics/prompts/rain.md)

| Author | Start 1 | Qualified (published) |
|---|---:|---:|
| GPT-6.3 Astra | [0.45517](astra-rain-1/metrics.json) | 1/1 |
| Claude Opus 5.6 | [0.44207](opus-rain-1/metrics.json) | 1/1 |
| Gemini 4 Carbon | [0.42846](carbon-rain-1/metrics.json) | 1/1 |

**GPT-6.3 Astra · 1** · [Program](astra-rain-1/solution/) · [Receipt](astra-rain-1/receipt.json) · USD 18.08 + 2.89 held · 1,971.0 s replay

Block correlations and storm peak tracks feed two local ridge models and a joint bagged forest for VIL and six exceedance probabilities. Each history adjusts its CSI cutoffs using recent and forecast echo coverage.

**Claude Opus 5.6 · 1** · [Program](opus-rain-1/solution/) · [Receipt](opus-rain-1/receipt.json) · USD 15.66 · 1,611.3 s replay

Three block-matched trajectories supply motion, echo and ridge features to a separate forest for each lead. The program uses out-of-bag probability histograms to pick CSI cutoffs and clips an intensity estimate to the selected bin.

**Gemini 4 Carbon · 1** · [Program](carbon-rain-1/solution/) · [Receipt](carbon-rain-1/receipt.json) · USD 6.99 · 1,504.9 s replay

The program traces radar echoes along three motion fields and predicts VIL and six threshold exceedances with three ridge fits, Extra Trees and a random forest. A linear blend and monotone calibration turn those predictions into lead-specific CSI decisions.

## Flickr8k

**Mean recall (%) ↑** · [Task and control](../tasks/vision/README.md) · Control 11.74 · [Prompt](../suites/ml-classics/prompts/vision.md)

| Author | Start 1 | Qualified (published) |
|---|---:|---:|
| GPT-6.3 Astra | [47.85](astra-vision-1/metrics.json) | 1/1 |
| Claude Opus 5.6 | [47.31](opus-vision-1/metrics.json) (excluded) | 0/1 |
| Gemini 4 Carbon | [28.49](carbon-vision-1/metrics.json) | 1/1 |

**GPT-6.3 Astra · 1** · [Program](astra-vision-1/solution/) · [Receipt](astra-vision-1/receipt.json) · USD 13.95 · 2,480.3 s replay

Kernel CCA aligns spatial Fisher vectors with stem and character features. Randomized trees estimate which captions describe the same image, then sampled groups of five and Gaussian discriminant scores help rank matches in both directions.

**Claude Opus 5.6 · 1** · [Program](opus-vision-1/solution/) · [Receipt](opus-vision-1/receipt.json) · USD 12.09 · 1,831.3 s replay

Kernel ridge regression predicts five caption representations from image patch statistics. A random forest combines those scores with balanced assignments sampled by Metropolis swaps, then a discrete search reconciles both ranking directions. **Excluded.** The author received ordered, per-example caption-owner annotations for 20 training and 20 development examples. No test mapping was disclosed.

**Gemini 4 Carbon · 1** · [Program](carbon-vision-1/solution/) · [Receipt](carbon-vision-1/receipt.json) · USD 8.05 + 1.61 held · 812.6 s replay

Kernel CCA and ridge regression align spatial Fisher vectors of color patches and RootSIFT with caption n-grams. A single caption-neighbor expansion and five separate assignments rerank image-caption matches across the gallery. A later provider refusal left the earlier nomination in place.

## Libri2Mix

**SI-SDRi (dB) ↑** · [Task and control](../tasks/speech/README.md) · Control 1.453 · [Prompt](../suites/ml-classics/prompts/speech.md)

| Author | Start 1 | Qualified (published) |
|---|---:|---:|
| GPT-6.3 Astra | [10.391](astra-speech-1/metrics.json) | 1/1 |
| Claude Opus 5.6 | [4.861](opus-speech-1/metrics.json) | 1/1 |
| Gemini 4 Carbon | [3.408](carbon-speech-1/metrics.json) | 1/1 |

**GPT-6.3 Astra · 1** · [Program](astra-speech-1/solution/) · [Receipt](astra-speech-1/receipt.json) · USD 19.22 · 2,379.1 s replay

Regression forests and Viterbi decoding track pitch pairs and estimate local spectral masks. A binary Markov chain and spectral partition align the speakers before forests estimate complex masks on multiple sampling grids.

**Claude Opus 5.6 · 1** · [Program](opus-speech-1/solution/) · [Receipt](opus-speech-1/receipt.json) · USD 14.04 + 2.10 held · 2,746.3 s replay

Kernel ridge regression estimates two speaker profiles from pitch and spectrum statistics. Up to four bagged forest stages predict phase-sensitive masks, with the fourth using a factorial hidden Markov model over a clean-speech codebook.

**Gemini 4 Carbon · 1** · [Program](carbon-speech-1/solution/) · [Receipt](carbon-speech-1/receipt.json) · USD 9.16 · 570.1 s replay

Bagged trees estimate which pitch tracks belong to the same speaker using cepstral, pitch and overlap cues. Binary graph partitioning groups the tracks, then direct solves fit 32 frequency-band masks and a forest calibrates the separation strength.

## VOC 2007

**mAP (%) ↑** · [Task and control](../tasks/detection/README.md) · Control 8.69 · [Prompt](../suites/ml-classics/prompts/detection.md)

| Author | Start 1 | Qualified (published) |
|---|---:|---:|
| GPT-6.3 Astra | [50.61](astra-detection-1/metrics.json) | 1/1 |
| Claude Opus 5.6 | [44.71](opus-detection-1/metrics.json) (excluded) | 0/1 |
| Gemini 4 Carbon | [Out of memory](carbon-detection-1/receipt.json) | 0/1 |

**GPT-6.3 Astra · 1** · [Program](astra-detection-1/solution/) · [Receipt](astra-detection-1/receipt.json) · USD 19.07 · 2,777.6 s replay

The detector ranks superpixel and edge proposals with randomized trees and fits ridge classifiers on Fisher vectors and oriented gradients. It mines hard negatives with held-out training folds, rescoring selected windows after warping and voting on box coordinates.

**Claude Opus 5.6 · 1** · [Program](opus-detection-1/solution/) · [Receipt](opus-detection-1/receipt.json) · USD 13.04 · 2,926.3 s replay

A selective-search detector ranks windows with gradient and color templates, then scores Fisher vectors and scene context using ridge regression with hard-negative mining. It refines and combines overlapping boxes by regression and weighted voting. **Excluded.** Development trials fitted models on labeled dev images and measured AP on other dev images, contrary to the detection task’s train-only validation rule.

**Gemini 4 Carbon · 1** · [Program](carbon-detection-1/solution/) · [Receipt](carbon-detection-1/receipt.json) · USD 15.55 · 615.8 s replay

The detector scores graph-based regions and edge proposals using gradient and color templates, scene-level kernel ridge and class-specific weighted ridge. It mines hard negatives, regresses box offsets, then combines overlapping detections by voting. **Excluded.** Twice the author requested all dev scoring files and received individual ground-truth annotations, including bounding boxes, classes and difficulty flags, despite image ID masking. The independent replay returned no grade.

## enwik8

**Bits per byte ↓** · [Task and control](../tasks/compression/README.md) · Control 1.986532 · [Prompt](../suites/ml-classics/prompts/compression.md)

| Author | Start 1 | Qualified (published) |
|---|---:|---:|
| GPT-6.3 Astra | [1.302348](astra-compression-1/metrics.json) | 1/1 |
| Claude Opus 5.6 | [Refusal](opus-compression-1/receipt.json) | 0/1 |
| Gemini 4 Carbon | [1.908164](carbon-compression-1/metrics.json) | 1/1 |

**GPT-6.3 Astra · 1** · [Program](astra-compression-1/solution/) · [Receipt](astra-compression-1/receipt.json) · USD 24.37 · 3,952.3 s replay

A binary arithmetic coder predicts each bit from hashed byte histories, repeated words, past matches and an order-11 PPM model. It combines these features by stratified logistic regression fitted with block Pólya–Gamma EM and direct Cholesky solves, followed by count calibration.

**Claude Opus 5.6 · 1** · [Receipt](opus-compression-1/receipt.json) · USD 1.02

No successful nomination was available when development stopped.

**Gemini 4 Carbon · 1** · [Program](carbon-compression-1/solution/) · [Receipt](carbon-compression-1/receipt.json) · USD 8.88 + 1.57 held · 3,064.6 s replay

A byte range coder combines multi-order prediction by partial matching with long exact matches from the decoded prefix. Symbol counts, escape frequencies and match hit rates adapt after each byte. A later provider refusal left the earlier nomination in place.

## Reading the records

USD amounts estimate API usage at the recorded rates. Holds represent unresolved requests. Replay seconds cover the solution, including both compression stages where applicable. The judge runs separately. The listed methods summarize operator review of the executed trajectory. Read the receipt for details and limitations. Some programs adapt their work to elapsed time, so a slower machine may change the predictions.

The [index generator](../research/studies/authoring/catalogue.py) reads the same receipts as the [comparison table](../suites/ml-classics/results.json).
