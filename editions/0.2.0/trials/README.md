# Programs and results

**72 of 72 attempts recorded · 72 programs delivered · 67 numeric grades · 46 qualifying grades**

Each row pairs two independent starts. Follow a grade to the native metrics, a program to its frozen files, or a receipt to its method review, selection history and usage. An excluded grade stays visible. Only two qualifying grades earn a mean. Failure never counts as a numerical zero.

[Protocol](../suites/ml-classics/METHODS.md) · [Review criteria](../docs/ELIGIBILITY.md) · [Development costs](../research/studies/authoring/README.md) · [Full precision CSV](../suites/ml-classics/results.csv) · [Verify a program](../docs/VERIFY.md)

[IWSLT14](#iwslt14) · [SEVIR](#sevir) · [Flickr8k](#flickr8k) · [Libri2Mix](#libri2mix) · [VOC 2007](#voc-2007) · [enwik8](#enwik8)

## IWSLT14

**BLEU ↑** · [Task and control](../tasks/translation/README.md) · Control 24.82 · [Prompt](../suites/ml-classics/prompts/translation.md)

| Author | Start 1 | Start 2 | Qualified | Mean |
|---|---:|---:|---:|---:|
| GPT-6 Luna | [20.15](luna-translation-1/metrics.json) | [Solver error](luna-translation-2/receipt.json) | 1/2 | — |
| DeepSeek V4.1 Flash 1214 | [23.29](flash-translation-1/metrics.json) (excluded) | [22.70](flash-translation-2/metrics.json) (excluded) | 0/2 | — |
| Claude Haiku 5.5 | [26.71](haiku-translation-1/metrics.json) (excluded) | [25.88](haiku-translation-2/metrics.json) (excluded) | 0/2 | — |
| MiniMax M4 | [15.62](m4-translation-1/metrics.json) | [17.03](m4-translation-2/metrics.json) (excluded) | 1/2 | — |
| Qwen4-Max | [23.00](qwen-translation-1/metrics.json) (excluded) | [23.06](qwen-translation-2/metrics.json) (excluded) | 0/2 | — |
| Gemini Helium | [29.61](helium-translation-1/metrics.json) | [30.09](helium-translation-2/metrics.json) (excluded) | 1/2 | — |

**GPT-6 Luna · 1** · [Program](luna-translation-1/solution/) · [Receipt](luna-translation-1/receipt.json) · USD 0.05 · 458.2 s replay

The program estimates word alignments in both directions by EM with a fixed positional prior. It counts aligned phrase pairs and English n-grams, then uses beam search to score translations by phrase frequency, lexical probability, fluency, length and reordering distance.

**GPT-6 Luna · 2** · [Program](luna-translation-2/solution/) · [Receipt](luna-translation-2/receipt.json) · USD 0.07 · 6.7 s replay

The program estimates bidirectional word and position alignments by EM, extracts phrase pairs and counts English n-grams. A beam search scores phrase choices and reorderings with a four-gram language model. The independent replay returned no grade.

**DeepSeek V4.1 Flash 1214 · 1** · [Program](flash-translation-1/solution/) · [Receipt](flash-translation-1/receipt.json) · USD 0.65 (CNY 4.35) · 135.7 s replay

The program estimates word alignments in both directions by normalizing expected counts under a fixed positional prior. It extracts phrase pairs and trains a discounted English four-gram model. Beam search combines their scores with phrase orientation and distance penalties. **Excluded.** The decoder retains five feature coefficients changed by the step 155 supervised search over candidate scores. Later word penalty changes leave those fitted terms in the ranking function without refitting.

**DeepSeek V4.1 Flash 1214 · 2** · [Program](flash-translation-2/solution/) · [Receipt](flash-translation-2/receipt.json) · USD 0.27 (CNY 1.83) + 0.35 held · 397.1 s replay

The program aligns words in both directions by EM and extracts phrase pairs. Beam search combines phrase and lexical scores with a five-gram language model, a reordering penalty and a reward for frequent phrases. **Excluded.** The submitted decoder reuses ranking weights fitted against development translations. The program rebuilds the phrase and language models but never refits those weights.

**Claude Haiku 5.5 · 1** · [Program](haiku-translation-1/solution/) · [Receipt](haiku-translation-1/receipt.json) · USD 1.78 · 267.8 s replay

A phrase-based translator aligns words in both directions and estimates phrase and reordering scores from the paired texts. Beam search combines these scores with a modified Kneser-Ney five-gram language model and weights tuned on development BLEU. **Excluded.** The submitted ranking vector matches the result of the development BLEU search. The search adjusted several feature coefficients and the final word reward. The program uses the fitted values without re-estimating them.

**Claude Haiku 5.5 · 2** · [Program](haiku-translation-2/solution/) · [Receipt](haiku-translation-2/receipt.json) · USD 1.96 · 851.1 s replay

The program splits rare German compounds by frequency, aligns words in both directions by EM and estimates phrase scores from counts. It tunes a linear ranking model on candidate translations and decodes by beam search with a five-gram English language model. **Excluded.** The submitted fallback retains ranking weights fitted to development references. Step 40 used them without refitting. The standard path can replace these weights and did so in the first evaluation.

**MiniMax M4 · 1** · [Program](m4-translation-1/solution/) · [Receipt](m4-translation-1/receipt.json) · USD 1.81 + 0.44 held · 195.6 s replay

Five passes of IBM Model 1 expectation maximization estimate word translation probabilities from the training and development pairs. A monotone beam of width 50 combines lexical scores, a word reward and a discounted English five-gram score. Each source word has up to 60 translation candidates and may also allow deletion.

**MiniMax M4 · 2** · [Program](m4-translation-2/solution/) · [Receipt](m4-translation-2/receipt.json) · USD 1.10 + 0.24 held · 485.0 s replay

The program estimates word alignments in both directions, counts aligned phrases and builds a five-gram English language model. Beam search ranks translations using a weighted sum of features. **Excluded.** The author fitted 11 decoder weights against development references and embedded the winning vector in the submission. The program rebuilds its translation tables and language model but reuses all 11 ranking weights without fitting them again.

**Qwen4-Max · 1** · [Program](qwen-translation-1/solution/) · [Receipt](qwen-translation-1/receipt.json) · USD 2.86 (CNY 19.19) · 1,270.9 s replay

Phrase-based statistical translation with bidirectional word alignment, a smoothed English five-gram model and monotone beam search. The final fit uses both training and development sentence pairs. **Excluded.** Three phrase and lexical score coefficients selected by optimizing development BLEU in step 33 remain in the submitted decoder. Later adjustments to word and phrase penalties did not rebuild those fitted terms.

**Qwen4-Max · 2** · [Program](qwen-translation-2/solution/) · [Receipt](qwen-translation-2/receipt.json) · USD 2.53 (CNY 16.92) · 141.5 s replay

The program aligns parallel text in both directions using EM and Viterbi counts, extracts phrase pairs and builds a discounted five-gram language model. Beam search ranks translations with a weighted sum of phrase, lexical, language, distortion and length features. **Excluded.** The submission carries a decoder scoring vector fitted against development references. The program rebuilds its translation and language models but copies the fitted weights directly into the decoder to rank new translations.

**Gemini Helium · 1** · [Program](helium-translation-1/solution/) · [Receipt](helium-translation-1/receipt.json) · USD 4.51 + 0.71 held · 2,582.5 s replay

Three hierarchical phrase decoders and one phrase-based decoder propose translations. The program learns alignments, translation rules and word and class n-grams from training pairs. It tunes decoder and reranking weights on development BLEU and selects one candidate using 30 features, including agreement among the proposed translations.

**Gemini Helium · 2** · [Program](helium-translation-2/solution/) · [Receipt](helium-translation-2/receipt.json) · USD 3.44 + 0.72 held · 1,844.5 s replay

The program estimates word alignments and n-gram probabilities from parallel text. Phrase-based and hierarchical decoders each translate two source variants. Four linear rankers score candidate translations, then a minimum Bayes risk decoder selects a translation by weighted n-gram agreement, length and posterior probability. **Excluded.** The submitted program reuses decoder, reranking and consensus weights fitted to development references. It rebuilds the underlying translation models but never refits these scoring components.

## SEVIR

**CSI-M ↑** · [Task and control](../tasks/rain/README.md) · Control 0.34961 · [Prompt](../suites/ml-classics/prompts/rain.md)

| Author | Start 1 | Start 2 | Qualified | Mean |
|---|---:|---:|---:|---:|
| GPT-6 Luna | [0.36691](luna-rain-1/metrics.json) (excluded) | [0.36464](luna-rain-2/metrics.json) | 1/2 | — |
| DeepSeek V4.1 Flash 1214 | [0.37636](flash-rain-1/metrics.json) | [0.39247](flash-rain-2/metrics.json) (excluded) | 1/2 | — |
| Claude Haiku 5.5 | [0.35326](haiku-rain-1/metrics.json) | [0.39731](haiku-rain-2/metrics.json) | 2/2 | 0.37529 |
| MiniMax M4 | [0.38438](m4-rain-1/metrics.json) | [0.39312](m4-rain-2/metrics.json) | 2/2 | 0.38875 |
| Qwen4-Max | [0.41061](qwen-rain-1/metrics.json) | [0.36601](qwen-rain-2/metrics.json) | 2/2 | 0.38831 |
| Gemini Helium | [0.42067](helium-rain-1/metrics.json) | [0.42688](helium-rain-2/metrics.json) | 2/2 | 0.42377 |

**GPT-6 Luna · 1** · [Program](luna-rain-1/solution/) · [Receipt](luna-rain-1/receipt.json) · USD 0.09 · 1,164.0 s replay

The program transports smoothed radar fields using backward optical flow. It thresholds three transported fields and fits three random forests on sampled training pixels for the higher intensity thresholds. It combines the six masks into an ordinal forecast. **Excluded.** The submitted program embeds two fitted output values. Development estimated the mean target intensity in each predicted band. Replay uses the rounded means for two bands without fitting that mapping again.

**GPT-6 Luna · 2** · [Program](luna-rain-2/solution/) · [Receipt](luna-rain-2/receipt.json) · USD 0.06 + 0.04 held · 2,287.9 s replay

The program estimates storm motion from the last two frames and warps earlier observations to each forecast time. Six random forests estimate threshold exceedance probabilities. Out-of-bag predictions set the decision cutoffs, and the highest threshold passed determines the forecast intensity.

**DeepSeek V4.1 Flash 1214 · 1** · [Program](flash-rain-1/solution/) · [Receipt](flash-rain-1/receipt.json) · USD 0.27 (CNY 1.79) + 0.10 held · 512.4 s replay

The program estimates global and affine motion by FFT cross-correlation and weighted ridge regression. It warps three recent radar frames and uses labeled pixel counts to choose a spatial filter and cutoff for each lead time and intensity threshold. Each pixel receives the highest threshold it clears, or zero.

**DeepSeek V4.1 Flash 1214 · 2** · [Program](flash-rain-2/solution/) · [Receipt](flash-rain-2/receipt.json) · USD 0.13 (CNY 0.89) · 929.5 s replay

Fourteen motion estimates extrapolate the last radar frame. For each threshold the program fits nonnegative ensemble weights and searches over spatial filters and lead-specific cutoffs using pooled CSI. It assigns intensity by the highest passing threshold. **Excluded.** The program carries a fitted background prediction into the submission. It uses the value that minimized development mean squared error for pixels below every forecast threshold without estimating that value again during independent fitting.

**Claude Haiku 5.5 · 1** · [Program](haiku-rain-1/solution/) · [Receipt](haiku-rain-1/receipt.json) · USD 0.72 + 0.27 held · 1,121.5 s replay

A forest of 120 randomized regression trees estimates exceedance probabilities for six radar thresholds at twelve lead times from motion and local echo features. The program smooths the probabilities and uses calibrated cutoffs to emit the highest qualifying threshold or zero.

**Claude Haiku 5.5 · 2** · [Program](haiku-rain-2/solution/) · [Receipt](haiku-rain-2/receipt.json) · USD 0.84 · 1,665.5 s replay

Two random forests estimate radar threshold exceedances at 12 lead times from motion and intensity features. A specialist replaces the four highest threshold estimates near echoes. The program smooths the estimates and chooses the intensity level with the largest cumulative margin above the probability cutoffs.

**MiniMax M4 · 1** · [Program](m4-rain-1/solution/) · [Receipt](m4-rain-1/receipt.json) · USD 0.58 · 133.5 s replay

The program averages motion from four recent frame pairs and advects radar fields. For each lead it counts target intensities by forecast value, local maximum, local mean and trend. It searches probability cuts for each threshold and clips a conditional mean to produce each forecast.

**MiniMax M4 · 2** · [Program](m4-rain-2/solution/) · [Receipt](m4-rain-2/receipt.json) · USD 0.46 · 154.2 s replay

The forecast blends two optical flow extrapolations of the latest radar frame. Training histograms estimate mean intensity and six exceedance probabilities. Development labels set probability cutoffs, and nested decisions constrain the predicted intensity.

**Qwen4-Max · 1** · [Program](qwen-rain-1/solution/) · [Receipt](qwen-rain-1/receipt.json) · USD 3.96 (CNY 26.54) · 890.2 s replay

Five optical flow estimates transport the last radar frame and a mask of valid trajectories. The program learns threshold exceedance frequencies by lead time and local conditions, smooths sparse counts with coarser counts, then averages the five forecasts and closes small gaps in the threshold masks.

**Qwen4-Max · 2** · [Program](qwen-rain-2/solution/) · [Receipt](qwen-rain-2/receipt.json) · USD 1.71 (CNY 11.48) · 1,154.2 s replay

Tiled phase correlation estimates motion. A weighted forest of 30 randomized trees learns eight intensity classes from advected radar features. Six calibrated probability cutoffs determine the highest reported intensity threshold at each pixel.

**Gemini Helium · 1** · [Program](helium-rain-1/solution/) · [Receipt](helium-rain-1/receipt.json) · USD 2.85 · 593.3 s replay

The program tracks storm motion, warps radar history and fits a ridge regression for each lead time and intensity threshold. It clips the predicted exceedance probabilities and chooses among seven intensity levels using a cumulative score.

**Gemini Helium · 2** · [Program](helium-rain-2/solution/) · [Receipt](helium-rain-2/receipt.json) · USD 2.48 · 2,125.5 s replay

The program estimates radar motion and storm features from each history. It fits two random forests per threshold on weighted training pixels, calibrates exceedance probabilities by isotonic regression and selects an intensity interval by a cumulative CSI rule. A four-band forecast supplies the intensity within that interval.

## Flickr8k

**Mean recall (%) ↑** · [Task and control](../tasks/vision/README.md) · Control 11.75 · [Prompt](../suites/ml-classics/prompts/vision.md)

| Author | Start 1 | Start 2 | Qualified | Mean |
|---|---:|---:|---:|---:|
| GPT-6 Luna | [Solver error](luna-vision-1/receipt.json) | [14.38](luna-vision-2/metrics.json) (excluded) | 0/2 | — |
| DeepSeek V4.1 Flash 1214 | [23.19](flash-vision-1/metrics.json) (excluded) | [19.64](flash-vision-2/metrics.json) | 1/2 | — |
| Claude Haiku 5.5 | [25.95](haiku-vision-1/metrics.json) | [27.39](haiku-vision-2/metrics.json) | 2/2 | 26.67 |
| MiniMax M4 | [13.67](m4-vision-1/metrics.json) | [14.90](m4-vision-2/metrics.json) | 2/2 | 14.29 |
| Qwen4-Max | [12.95](qwen-vision-1/metrics.json) (excluded) | [Solver error](qwen-vision-2/receipt.json) | 0/2 | — |
| Gemini Helium | [35.17](helium-vision-1/metrics.json) | [38.96](helium-vision-2/metrics.json) | 2/2 | 37.06 |

**GPT-6 Luna · 1** · [Program](luna-vision-1/solution/) · [Receipt](luna-vision-1/receipt.json) · USD 0.11 · 2.7 s replay

The program pairs handcrafted image features with plain and stemmed caption counts weighted by TF-IDF. It blends three ridge regressions and two canonical correlation models, then discounts images and captions that score highly across the gallery. The independent replay returned no grade.

**GPT-6 Luna · 2** · [Program](luna-vision-2/solution/) · [Receipt](luna-vision-2/receipt.json) · USD 0.15 + 0.06 held · 446.4 s replay

The program pairs handcrafted image features with stemmed TF-IDF captions. It combines nearest-neighbor transfer, ridge regression in both directions, canonical correlation analysis and randomized trees, then boosts pairs selected by a five-slot assignment. **Excluded.** The submission retains the score weights and assignment bonus selected together against development matches in step 45. It refits the underlying predictors without refitting their ranking function. A later provider refusal left the earlier nomination in place.

**DeepSeek V4.1 Flash 1214 · 1** · [Program](flash-vision-1/solution/) · [Receipt](flash-vision-1/receipt.json) · USD 0.16 (CNY 1.06) · 1,880.8 s replay

Four regularized canonical correlation models link visual descriptors to caption vectors built from TF-IDF and word co-occurrence counts. The program standardizes each similarity matrix by column and row and combines the four matrices with fixed weights. **Excluded.** Step 60 fitted a linear combination of image and caption scores to development assignments over 720 weight vectors. The submission reuses the winning weights without fitting the combination again.

**DeepSeek V4.1 Flash 1214 · 2** · [Program](flash-vision-2/solution/) · [Receipt](flash-vision-2/receipt.json) · USD 0.13 (CNY 0.87) + 0.13 held · 952.6 s replay

The program learns patch and RootSIFT codebooks and builds caption vectors from word sequences. Ridge regression, kernel ridge regression and canonical correlation analysis relate images to captions. It combines standardized scores and balances the gallery to match five captions per image.

**Claude Haiku 5.5 · 1** · [Program](haiku-vision-1/solution/) · [Receipt](haiku-vision-1/receipt.json) · USD 1.00 · 729.6 s replay

Two kernel ridge regressions match handcrafted image descriptors to stemmed TF-IDF captions in both directions. The program combines their standardized cosine scores and applies Sinkhorn scaling across the gallery.

**Claude Haiku 5.5 · 2** · [Program](haiku-vision-2/solution/) · [Receipt](haiku-vision-2/receipt.json) · USD 0.95 + 0.23 held · 936.0 s replay

The program represents images with spatial Fisher vectors and captions with TF-IDF. It combines two ridge regressions and regularized canonical correlation analysis, then balances scores across the unlabeled gallery with Sinkhorn scaling.

**MiniMax M4 · 1** · [Program](m4-vision-1/solution/) · [Receipt](m4-vision-1/receipt.json) · USD 0.58 · 457.9 s replay

The program fits kernel ridge regression on six groups of image descriptors to predict similarity to gallery captions from the mean TF-IDF vectors of paired captions. It combines a correction for frequently high scores with Sinkhorn scaling across the gallery.

**MiniMax M4 · 2** · [Program](m4-vision-2/solution/) · [Receipt](m4-vision-2/receipt.json) · USD 0.64 + 0.27 held · 353.7 s replay

The program pairs color and texture descriptors with stemmed TF-IDF caption features. It combines neighbor transfer in both directions with seven kernel ridge regressions and balances the resulting scores over the unlabeled gallery.

**Qwen4-Max · 1** · [Program](qwen-vision-1/solution/) · [Receipt](qwen-vision-1/receipt.json) · USD 1.70 (CNY 11.42) · 1,163.6 s replay

The program combines canonical correlation, nearest neighbor matching and tree regression of word weights using handcrafted image features and caption statistics. It smooths scores across similar images and balances the gallery to five captions per image and one image per caption. **Excluded.** The submitted ranker keeps the winning tree and nearest neighbor coefficients from the joint development search at step 33. It does not re-estimate them. The separate graph recurrence remains disputed.

**Qwen4-Max · 2** · [Program](qwen-vision-2/solution/) · [Receipt](qwen-vision-2/receipt.json) · USD 2.46 (CNY 16.45) · 2.4 s replay

Five regularized canonical correlation models align color, texture and RootSIFT features with averages of caption TF-IDF vectors. The program averages standardized cosine scores and applies Sinkhorn scaling to the full gallery. The independent replay returned no grade.

**Gemini Helium · 1** · [Program](helium-vision-1/solution/) · [Receipt](helium-vision-1/receipt.json) · USD 3.54 · 2,357.3 s replay

The program learns visual codebooks and word associations between captions of the same image. It combines kernel canonical correlation and ridge regression, then reranks pairs using neighboring captions and inferred groups of five.

**Gemini Helium · 2** · [Program](helium-vision-2/solution/) · [Receipt](helium-vision-2/receipt.json) · USD 3.15 · 2,180.2 s replay

The program combines color, texture and local patch kernels with word and character counts. Ridge regression and canonical correlation link images and captions. It expands captions with similar descriptions and reranks each image's list to reduce repetition.

## Libri2Mix

**SI-SDRi (dB) ↑** · [Task and control](../tasks/speech/README.md) · Control 1.453 · [Prompt](../suites/ml-classics/prompts/speech.md)

| Author | Start 1 | Start 2 | Qualified | Mean |
|---|---:|---:|---:|---:|
| GPT-6 Luna | [1.328](luna-speech-1/metrics.json) | [0.776](luna-speech-2/metrics.json) | 2/2 | 1.052 |
| DeepSeek V4.1 Flash 1214 | [2.724](flash-speech-1/metrics.json) (excluded) | [3.149](flash-speech-2/metrics.json) | 1/2 | — |
| Claude Haiku 5.5 | [1.984](haiku-speech-1/metrics.json) | [1.165](haiku-speech-2/metrics.json) | 2/2 | 1.574 |
| MiniMax M4 | [0.375](m4-speech-1/metrics.json) | [1.062](m4-speech-2/metrics.json) | 2/2 | 0.718 |
| Qwen4-Max | [2.144](qwen-speech-1/metrics.json) | [2.030](qwen-speech-2/metrics.json) | 2/2 | 2.087 |
| Gemini Helium | [4.730](helium-speech-1/metrics.json) | [2.274](helium-speech-2/metrics.json) (disputed) | 1/2 | — |

**GPT-6 Luna · 1** · [Program](luna-speech-1/solution/) · [Receipt](luna-speech-1/receipt.json) · USD 0.20 · 2,097.2 s replay

The separator tracks two pitches by autocorrelation, groups them by log pitch and smooths the dominant track with Viterbi decoding. It combines harmonics and spectral profiles into complementary masks. Five tree ensembles predict how strongly to blend each pair of estimates with the mixture.

**GPT-6 Luna · 2** · [Program](luna-speech-2/solution/) · [Receipt](luna-speech-2/receipt.json) · USD 0.14 · 1,124.5 s replay

A multi-output regression forest maps three frames of spectral features to the power share of a source chosen by voicing and pitch. The program smooths and sharpens this mask, then reconstructs two waveforms from complementary masks.

**DeepSeek V4.1 Flash 1214 · 1** · [Program](flash-speech-1/solution/) · [Receipt](flash-speech-1/receipt.json) · USD 0.49 (CNY 3.27) + 0.09 held · 704.3 s replay

The selected program orders clean training sources by median pitch and fits ridge regressions on Gaussian similarities to sampled training frames. It averages ratio masks and phase-sensitive masks, sharpens them and blends waveform estimates at two time resolutions. **Excluded.** Discarded speech experiments repeatedly fitted continuous nonnegative gains by projected coordinate gradient updates to reduce spectral reconstruction error.

**DeepSeek V4.1 Flash 1214 · 2** · [Program](flash-speech-2/solution/) · [Receipt](flash-speech-2/receipt.json) · USD 0.23 (CNY 1.56) + 0.16 held · 2,371.2 s replay

An ExtraTrees classifier scores candidate pitches against pitch estimates from isolated voices. Weighted clustering and a Viterbi search track the two voices. Two ExtraTrees regressors estimate spectral masks from pitch, magnitude and phase features. The separator sharpens the masks and reconstructs each voice using the mixture phase.

**Claude Haiku 5.5 · 1** · [Program](haiku-speech-1/solution/) · [Receipt](haiku-speech-1/receipt.json) · USD 1.90 · 907.3 s replay

A random forest estimates pitch salience from harmonic features. A second forest uses this evidence and two autocorrelation peaks to predict a phase-sensitive mask. The program smooths and sharpens the mask, then reconstructs both waveforms with complementary masks.

**Claude Haiku 5.5 · 2** · [Program](haiku-speech-2/solution/) · [Receipt](haiku-speech-2/receipt.json) · USD 2.08 · 851.8 s replay

Two random forests learn to score individual pitches and pitch pairs from clean training speech. The program averages harmonic masks for likely pairs, smooths and sharpens the result, then reconstructs two waveforms per mixture.

**MiniMax M4 · 1** · [Program](m4-speech-1/solution/) · [Receipt](m4-speech-1/receipt.json) · USD 1.45 + 0.38 held · 12.8 s replay

The program measures harmonic pitch salience in each mixture and smooths a gain curve tuned on development labels. It returns the original mixture and a gated copy. The two estimates need not sum to the input.

**MiniMax M4 · 2** · [Program](m4-speech-2/solution/) · [Receipt](m4-speech-2/receipt.json) · USD 1.37 + 0.24 held · 42.3 s replay

The separator clusters harmonic peaks by log pitch within each mixture and tracks two voices with Viterbi decoding. It estimates smooth spectral envelopes from Gaussian conditional moments and reconstructs both waveforms with softened Wiener masks.

**Qwen4-Max · 1** · [Program](qwen-speech-1/solution/) · [Receipt](qwen-speech-1/receipt.json) · USD 4.12 (CNY 27.63) · 1,453.0 s replay

A forest predicts a time-frequency mask from the mixture spectrum and dominant pitch. Within each recording, two log-pitch clusters and a two-state Viterbi path assign the mask and its complement to the speakers before inverse Fourier synthesis.

**Qwen4-Max · 2** · [Program](qwen-speech-2/solution/) · [Receipt](qwen-speech-2/receipt.json) · USD 2.74 (CNY 18.36) · 2,015.7 s replay

A random forest estimates the spectral magnitude share of the speaker with lower median pitch. It uses local spectral context and two pitch tracks. A sharpened, median-filtered mask and its complement separate the two waveforms using mixture phase.

**Gemini Helium · 1** · [Program](helium-speech-1/solution/) · [Receipt](helium-speech-1/receipt.json) · USD 4.20 · 2,769.4 s replay

Extra Trees score pitch candidates and speaker matches. A binary partition groups voiced segments using timbre and pitch. Two forests estimate complementary time-frequency masks, with the second forest applied twice after re-estimating pitch from the separated waveforms.

**Gemini Helium · 2** · [Program](helium-speech-2/solution/) · [Receipt](helium-speech-2/receipt.json) · USD 4.05 · 1,946.6 s replay

The program combines a Gaussian mixture model of speech spectra with harmonic pitch tracking. It groups short tracks by speaker, then combines ridge regression and two tree ensembles to predict complementary time-frequency masks for each mixture. **Disputed.** A discarded experiment repeatedly propagated continuous speaker assignments through a graph and used them to separate speech. The update admits both a statistical mean field interpretation and a recurrent neural network interpretation.

## VOC 2007

**mAP (%) ↑** · [Task and control](../tasks/detection/README.md) · Control 8.69 · [Prompt](../suites/ml-classics/prompts/detection.md)

| Author | Start 1 | Start 2 | Qualified | Mean |
|---|---:|---:|---:|---:|
| GPT-6 Luna | [7.02](luna-detection-1/metrics.json) | [Timeout](luna-detection-2/receipt.json) | 1/2 | — |
| DeepSeek V4.1 Flash 1214 | [4.71](flash-detection-1/metrics.json) | [4.75](flash-detection-2/metrics.json) | 2/2 | 4.73 |
| Claude Haiku 5.5 | [7.31](haiku-detection-1/metrics.json) | [8.33](haiku-detection-2/metrics.json) | 2/2 | 7.82 |
| MiniMax M4 | [1.93](m4-detection-1/metrics.json) | [0.17](m4-detection-2/metrics.json) (excluded) | 1/2 | — |
| Qwen4-Max | [7.48](qwen-detection-1/metrics.json) | [13.57](qwen-detection-2/metrics.json) | 2/2 | 10.53 |
| Gemini Helium | [15.59](helium-detection-1/metrics.json) | [Out of memory](helium-detection-2/receipt.json) | 1/2 | — |

**GPT-6 Luna · 1** · [Program](luna-detection-1/solution/) · [Receipt](luna-detection-1/receipt.json) · USD 0.13 · 3,144.1 s replay

The detector fits ridge classifiers to histograms of oriented gradients from object and background crops. It mines hard negatives, refits the classifiers and adjusts multiscale window scores with a Gaussian mixture over box sizes and centers before suppressing overlapping detections.

**GPT-6 Luna · 2** · [Program](luna-detection-2/solution/) · [Receipt](luna-detection-2/receipt.json) · USD 0.07 · 3,600.8 s replay

A weighted ridge model ranks sliding windows by histograms of oriented gradients. A forest of randomized trees scores shortlisted windows using principal components of shape and color descriptors. The detector suppresses overlapping boxes within each class. The independent replay returned no grade.

**DeepSeek V4.1 Flash 1214 · 1** · [Program](flash-detection-1/solution/) · [Receipt](flash-detection-1/receipt.json) · USD 0.33 (CNY 2.23) · 2,578.1 s replay

The detector scans multiscale histograms of oriented gradients with aspect-specific ridge templates. Per-class random forests rerank windows using pooled gradients, color, geometry and template scores before nonmaximum suppression.

**DeepSeek V4.1 Flash 1214 · 2** · [Program](flash-detection-2/solution/) · [Receipt](flash-detection-2/receipt.json) · USD 0.31 (CNY 2.09) · 2,117.2 s replay

Two detectors scan multiscale histograms of oriented gradients with weighted ridge filters for each class and aspect ratio. A second ridge fit scores shortlisted windows using features centered on background means by scale. The ensemble keeps high scoring boxes by class with nonmaximum suppression.

**Claude Haiku 5.5 · 1** · [Program](haiku-detection-1/solution/) · [Receipt](haiku-detection-1/receipt.json) · USD 2.00 · 1,357.0 s replay

The detector fits linear class templates and box regressors for five window shapes using ridge regression on histograms of oriented gradients. It scores original and mirrored windows, adds a log-area prior, suppresses overlaps and refines the surviving boxes.

**Claude Haiku 5.5 · 2** · [Program](haiku-detection-2/solution/) · [Receipt](haiku-detection-2/receipt.json) · USD 2.28 · 1,940.8 s replay

The detector fits linear discriminants to histograms of oriented gradients from augmented object boxes and sampled background windows. It scans an image pyramid, suppresses overlapping detections, refines boxes by ridge regression and adds a separate image classifier score.

**MiniMax M4 · 1** · [Program](m4-detection-1/solution/) · [Receipt](m4-detection-1/receipt.json) · USD 1.48 + 0.26 held · 993.9 s replay

The detector clusters box shapes and fits rigid templates to histograms of oriented gradients. It realigns positive windows, mines hard negatives and refits by ridge regression. A second ridge solve adjusts boxes. A random forest reranks surviving detections using geometry and other scores from the same image.

**MiniMax M4 · 2** · [Program](m4-detection-2/solution/) · [Receipt](m4-detection-2/receipt.json) · USD 1.59 · 1,107.2 s replay

The detector groups objects by aspect ratio and fits coarse and fine templates to histograms of oriented gradients. It solves weighted ridge systems again after mining hard negatives. It ranks windows by standardized coarse scores, refines them with fine templates and suppresses overlapping detections. **Excluded.** The logistic classifier in step 30 accepted an update along the negative gradient of the training loss. Its first line search started from zero with no curvature history. The restriction includes discarded experiments.

**Qwen4-Max · 1** · [Program](qwen-detection-1/solution/) · [Receipt](qwen-detection-1/receipt.json) · USD 3.17 (CNY 21.23) · 3,196.3 s replay

The detector merges neighboring regions and describes each proposal with HOG, color, geometry and spatial histograms of SIFT visual words. It fits weighted ridge classifiers and box regressors by class, then refines and suppresses overlapping detections.

**Qwen4-Max · 2** · [Program](qwen-detection-2/solution/) · [Receipt](qwen-detection-2/receipt.json) · USD 2.97 (CNY 19.90) · 3,235.0 s replay

The detector merges image segments into candidate boxes and pools orientation, color and geometry features. Ridge classifiers mine hard negatives and shortlist boxes. Per-class randomized trees rescore the candidates, a shared ridge model adjusts box coordinates and nonmaximum suppression removes overlaps.

**Gemini Helium · 1** · [Program](helium-detection-1/solution/) · [Receipt](helium-detection-1/receipt.json) · USD 3.15 · 856.8 s replay

The detector merges image regions to propose boxes, pools multiscale RootSIFT descriptors into spatial Fisher vectors and fits a weighted ridge classifier for each class. It ranks boxes by linear score and suppresses overlapping detections.

**Gemini Helium · 2** · [Program](helium-detection-2/solution/) · [Receipt](helium-detection-2/receipt.json) · USD 2.74 · 1,320.5 s replay

The detector proposes regions by merging segments and scoring edges. It combines Fisher vectors, oriented gradients, color and texture with image context. It refits ridge models after mining hard negatives, combines out-of-fold scores and refines boxes before Gaussian Soft-NMS. The independent replay returned no grade.

## enwik8

**Bits per byte ↓** · [Task and control](../tasks/compression/README.md) · Control 1.986532 · [Prompt](../suites/ml-classics/prompts/compression.md)

| Author | Start 1 | Start 2 | Qualified | Mean |
|---|---:|---:|---:|---:|
| GPT-6 Luna | [1.708876](luna-compression-1/metrics.json) | [1.881548](luna-compression-2/metrics.json) | 2/2 | 1.795212 |
| DeepSeek V4.1 Flash 1214 | [1.578510](flash-compression-1/metrics.json) (excluded) | [1.503406](flash-compression-2/metrics.json) | 1/2 | — |
| Claude Haiku 5.5 | [1.465430](haiku-compression-1/metrics.json) (excluded) | [1.529678](haiku-compression-2/metrics.json) (excluded) | 0/2 | — |
| MiniMax M4 | [1.751623](m4-compression-1/metrics.json) (excluded) | [1.854380](m4-compression-2/metrics.json) | 1/2 | — |
| Qwen4-Max | [2.001382](qwen-compression-1/metrics.json) | [1.861773](qwen-compression-2/metrics.json) | 2/2 | 1.931577 |
| Gemini Helium | [1.527128](helium-compression-1/metrics.json) | [1.502150](helium-compression-2/metrics.json) (excluded) | 1/2 | — |

**GPT-6 Luna · 1** · [Program](luna-compression-1/solution/) · [Receipt](luna-compression-1/receipt.json) · USD 0.17 + 0.05 held · 1,060.9 s replay

An arithmetic coder predicts each byte from global counts, dense one- and two-byte contexts and hashed contexts up to 22 bytes. It blends the observed frequencies with a bonus for the last continuation and passes unused probability mass to shorter contexts. The decoder rebuilds the same counts as it restores the stream.

**GPT-6 Luna · 2** · [Program](luna-compression-2/solution/) · [Receipt](luna-compression-2/receipt.json) · USD 0.10 · 325.9 s replay

An order-six prediction by partial matching model counts the bytes following each suffix. It codes a byte or an escape with arithmetic coding, backing off to shorter suffixes and excluding continuations already considered. The decoder rebuilds the same counts from the restored prefix.

**DeepSeek V4.1 Flash 1214 · 1** · [Program](flash-compression-1/solution/) · [Receipt](flash-compression-1/receipt.json) · USD 0.39 (CNY 2.60) · 5,841.2 s replay

The selected encoder mixes bit counts and past matches using a separate ridge logistic regression for each context. It samples the first 40 million bytes or less, stores quantized coefficients in the archive and calibrates bit probabilities with three count tables for arithmetic coding. **Excluded.** A development run erased the cross terms of a coupled logistic fit. Each round scaled each component of the gradient by its own inverse curvature and bounded the updated coefficients. The rules exclude these simultaneous projected coordinate updates even though the author repaired the fit before nomination.

**DeepSeek V4.1 Flash 1214 · 2** · [Program](flash-compression-2/solution/) · [Receipt](flash-compression-2/receipt.json) · USD 0.33 (CNY 2.21) · 2,606.3 s replay

A bitwise arithmetic coder combines 25 hashed context predictors and a history match with fixed log odds weights. Seven empirical probability maps calibrate the estimate as the stream advances.

**Claude Haiku 5.5 · 1** · [Program](haiku-compression-1/solution/) · [Receipt](haiku-compression-1/receipt.json) · USD 1.62 · 2,870.7 s replay

A binary arithmetic coder predicts each bit from adaptive context counts and earlier byte matches. Four context gated probit models feed three more. Each updates Gaussian moments from the observed bit. Two calibration tables adjust the final probability. **Excluded.** Two layers learn context-selected projections. Nonlinear variance normalization of the first layer feeds trainable combinations in the second. We excluded this neural architecture despite a valid local Bayesian interpretation of each individual update.

**Claude Haiku 5.5 · 2** · [Program](haiku-compression-2/solution/) · [Receipt](haiku-compression-2/receipt.json) · USD 1.91 · 2,530.9 s replay

The submitted arithmetic coder predicts bits from byte, word, tag and match histories. It fits three linear discriminants from discounted class moments, averages their scores and interpolates two calibration tables. The decoder rebuilds the same state from the recovered prefix. **Excluded.** A discarded development experiment used a gated linear network. Several context selected discriminants fed a further learned projection selected by bit position. Both levels adapted to the same bits. The neural network restriction covers development even though the submitted compressor averages the first level scores.

**MiniMax M4 · 1** · [Program](m4-compression-1/solution/) · [Receipt](m4-compression-1/receipt.json) · USD 1.73 · 1,563.1 s replay

A binary arithmetic coder combines 20 context count estimates and a six byte match signal in a logistic pool. Bit position and the previous byte select fixed coefficients. Three count tables calibrate the prediction as each segment is coded. **Excluded.** The final codec uses a table of 336 mixing coefficients fitted on observed development bits. Neither entry point re-estimates that component during independent execution.

**MiniMax M4 · 2** · [Program](m4-compression-2/solution/) · [Receipt](m4-compression-2/receipt.json) · USD 1.50 · 1,875.4 s replay

The range coder predicts each byte from context counts up to order seven and earlier matches. It weights matches by their observed success rate and calibrates symbol probabilities with running counts. The decoder rebuilds the same statistics from the decoded prefix.

**Qwen4-Max · 1** · [Program](qwen-compression-1/solution/) · [Receipt](qwen-compression-1/receipt.json) · USD 3.04 (CNY 20.37) · 4,233.2 s replay

A bitwise range coder pools 14 forecasts from byte histories, word fragments, spaced bytes and a repeated sequence. Each tree node tracks the likelihoods of fixed forecasts. An online count table calibrates the root probability.

**Qwen4-Max · 2** · [Program](qwen-compression-2/solution/) · [Receipt](qwen-compression-2/receipt.json) · USD 2.28 (CNY 15.27) · 194.5 s replay

The range coder predicts each byte from a word prefix and byte contexts of orders six through zero. It backs off on an escape, excludes symbols already tried and updates counts as each byte becomes known.

**Gemini Helium · 1** · [Program](helium-compression-1/solution/) · [Receipt](helium-compression-1/receipt.json) · USD 8.72 · 3,997.9 s replay

The encoder builds a dictionary from the input and range codes the transformed bytes. It combines byte and token counts, partial matches and recency estimates using recent expert losses, a separate ridge fit, calibration counts and likelihood-based mixtures.

**Gemini Helium · 2** · [Program](helium-compression-2/solution/) · [Receipt](helium-compression-2/receipt.json) · USD 9.00 · 3,752.5 s replay

The submitted codec builds a dictionary from the input and range codes the dictionary and transformed stream. It combines byte and token counts, suffix contexts and matches using parallel ridge regressions, empirical calibration tables and a fixed share mixture. **Excluded.** Two discarded development experiments trained a gated network for bit prediction. A second context dependent ridge regression learned signed weights on predictions from earlier fitted regressions. Both levels adapted to observed bits. The neural network restriction applies throughout development.

## Reading the records

USD amounts estimate API usage at the recorded rates. DeepSeek and Qwen charges use 6.6998 CNY per USD. Holds represent unresolved requests. Replay seconds cover the solution, including both compression stages where applicable. The judge runs separately. The listed methods summarize operator review of the executed trajectory. Read the receipt for details and limitations. Some programs adapt their work to elapsed time, so a slower machine may change the predictions.

The [index generator](../research/studies/authoring/catalogue.py) reads the same receipts as the [comparison table](../suites/ml-classics/results.json).
