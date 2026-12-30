# Historical evidence

Run `python3 -B evidence/verify.py` from the repository root with Python 3.10 or newer.
The [verifier](verify.py) needs only this folder and the standard library. It reads
the [inventory](manifest.json) and receipts without executing submitted programs.
These experiments used a **turn budget**. Keep them separate from the timed ML Classics comparison.

## What the check establishes

* The 23 source trees agree with the replay receipts. Prompt hashes, task identities,
  resource limits, score denominators and grader digests agree across matched trials.
* Native scores are recomputed from aggregated counts or statistics. The check covers
  BLEU counts and lengths, CSI and normalized MSE, both recall directions, per-class AP,
  input and output SI-SDR, and compressed bytes with and without submitted source.
* The check re-prices Astra usage, sums the older cost receipts, verifies failure
  accounting and recomputes the historical comparison. It checks the recorded
  bootstrap intervals for consistency with the corresponding point estimates.

The verifier pins the digest of the three historical data folders. This verifies
consistency within a release. There is no independent signature. The check cannot
establish service identity, certify eligibility, recreate author conversations,
recalculate intervals from private observations, or
prove that a solver produced a given prediction. Replaying a program needs the
dataset and an isolated evaluator. Programs can branch on elapsed time and hardware.
Historical gallery permutations are withheld. A fresh permutation can affect retrieval.

## Astra pilot

GPT-6.3 Astra at maximum reasoning produced **11 submissions from 10 independent
starts and one revision**. Eight independent programs passed strict review across
six tasks. [Summary](pilot/summary.json) · [Baselines](pilot/baselines.json) ·
[Tools](pilot/tools.json) · [Example prompt](pilot/translation-01/prompt.md).

The six pilot controls used the same data and scorer as the submitted programs.
The retrieval denominator includes 1,000 image queries and 5,000 caption queries.

| Task | Test scope | Control | Direction |
|---|---|---:|---|
| enwik8 | 100,000,000 bytes | 1.98653 bits per byte | Lower |
| VOC07 | 4,952 images | 8.68718% mAP | Higher |
| SEVIR | 256 windows from 256 events | 0.34961 CSI-M | Higher |
| Libri2Mix | 3,000 mixtures | 1.45283 dB SI-SDRi | Higher |
| IWSLT14 German to English | 6,750 segments | 24.82478 BLEU | Higher |
| Flickr8k | 6,000 queries | 11.75333% mean recall | Higher |

| Submitted source | Metric | Score | Review and receipt | Calls / cap | Est. USD | Held USD |
|---|---|---:|---|---:|---:|---:|
| [compression-01](pilot/compression-01/solution/) | Bits per byte ↓ | 1.34396 | [eligible](pilot/compression-01/receipt.json) | 29/30 | 5.8391 | 1.2950 |
| [detection-01](pilot/detection-01/solution/) | VOC2007 mAP@0.5 (%) | 47.62041 | [excluded](pilot/detection-01/receipt.json) | 34/34 | 4.9543 | 0.0000 |
| [detection-02](pilot/detection-02/solution/) | VOC2007 mAP@0.5 (%) | 44.89504 | [eligible](pilot/detection-02/receipt.json) | 33/34 | 5.4239 | 0.0000 |
| [detection-03](pilot/detection-03/solution/) | VOC2007 mAP@0.5 (%) | 47.57841 | [revision](pilot/detection-03/receipt.json) | 19/20 | 3.2219 | 0.0000 |
| [rain-01](pilot/rain-01/solution/) | CSI-M | 0.44804 | [eligible](pilot/rain-01/receipt.json) | 29/30 | 5.2783 | 0.0000 |
| [speech-01](pilot/speech-01/solution/) | SI-SDRi (dB) | 9.87233 | [eligible](pilot/speech-01/receipt.json) | 34/34 | 5.6217 | 0.0000 |
| [speech-02](pilot/speech-02/solution/) | SI-SDRi (dB) | 8.56141 | [excluded](pilot/speech-02/receipt.json) | 33/34 | 5.3642 | 0.0000 |
| [translation-01](pilot/translation-01/solution/) | BLEU | 32.62988 | [eligible](pilot/translation-01/receipt.json) | 29/30 | 6.1719 | 3.4267 |
| [translation-02](pilot/translation-02/solution/) | BLEU | 31.97731 | [eligible](pilot/translation-02/receipt.json) | 29/30 | 7.0132 | 1.5055 |
| [vision-01](pilot/vision-01/solution/) | Mean recall (%) | 49.74667 | [eligible](pilot/vision-01/receipt.json) | 34/34 | 4.4101 | 0.0000 |
| [vision-02](pilot/vision-02/solution/) | Mean recall (%) | 46.84333 | [eligible](pilot/vision-02/receipt.json) | 33/34 | 5.2426 | 0.0000 |

Each directory contains a verbatim prompt, the submitted source and a JSON receipt.
The `declaration` field preserves the author's descriptions and development claims.
The separate `review` and `eligibility` fields record the historical adjudication.
The nine eligible submissions include one revision. Filter the eligible rows
for `parent` equal to `null` to count the eight independent entries. Hidden
grades were withheld from the author. Follow-up counts varied across tasks.

* [Detection 01](pilot/detection-01/solution/svm.cpp) used a projected partial-gradient
  update. [Detection 02](pilot/detection-02/prompt.md) added an explicit restriction
  and lowered the API ceiling from USD 30 to 12. [Detection 03](pilot/detection-03/prompt.md)
  inherited 01's source and replaced both solvers. Count the parent when costing the revision.
* [Speech 02](pilot/speech-02/solution/solve.h) was held out because its iterated
  graph dynamics resemble recurrent neural inference. Speech 01 used a linear
  postfilter fitted to 240 development mixtures.
* Translation 01 rebuilt its conversation from its own seven prior tool exchanges
  after service errors. The workspace and accounting continued across that reset.

Each attempt had 4 CPU cores and 16 GiB. The cap was 16,000 generated tokens per
call, 900 seconds per development command and 3,600 seconds per replay entry point.
The lean compression environment used separate encoder and decoder invocations.
Across the 11 submissions the recorded development CPU was 38.13 core-hours
and solver replays used 24.66. Eight timeout commands lack CPU measurements.
Replay sums exclude the scoring step. The records include 325 shell invocations
and 37 nonzero exits. The `commands` array contains resource statistics only.

Including one preflight, the 337 metered calls cost an estimated **USD 58.5421744**.
Five calls without usage receipts account for another **USD 6.2272 held**.
These are historical estimates without invoice reconciliation. The pilot counted
ordinary input, cache reads, cache writes and output at USD 8, 0.40, 10 and 40
per million tokens. Above 272,000 input tokens the three input rates doubled and
output was USD 60 per million. The shared pilot ceiling was USD 200.

## Earlier models

The [comparison](generations/comparison.json) takes the six Astra 01 entries above
and these 12 submissions. Suffix 51 denotes GPT-5.1 high and 54 denotes GPT-5.4
xhigh. Of the **18 positions**, 17 received grades and 14 were eligible. Translation,
radar, retrieval and compression have all three eligible grades. These single trials
cannot establish a ranking or a scaling law.

| Submitted source | Metric | Score | Review and receipt | Calls / cap | Est. USD | Held USD |
|---|---|---:|---|---:|---:|---:|
| [compression-51](generations/compression-51/solution/) | Bits per byte ↓ | 1.98147 | [eligible](generations/compression-51/receipt.json) | 19/30 | 0.3618 | 0.0000 |
| [compression_2-54](generations/compression_2-54/solution/) | Bits per byte ↓ | 1.87061 | [eligible](generations/compression_2-54/receipt.json) | 30/30 | 1.1613 | 0.0000 |
| [detection-51](generations/detection-51/solution/) | VOC2007 mAP@0.5 (%) | 0.17045 | [eligible](generations/detection-51/receipt.json) | 34/34 | 0.8591 | 0.0000 |
| [detection-54](generations/detection-54/solution/) | VOC2007 mAP@0.5 (%) | timeout + OOM | [unscored](generations/detection-54/receipt.json) | 34/34 | 1.3060 | 0.0000 |
| [rain-51](generations/rain-51/solution/) | CSI-M | 0.29285 | [eligible](generations/rain-51/receipt.json) | 22/30 | 0.7152 | 0.0000 |
| [rain-54](generations/rain-54/solution/) | CSI-M | 0.36184 | [eligible](generations/rain-54/receipt.json) | 30/30 | 0.7843 | 0.0000 |
| [speech-51](generations/speech-51/solution/) | SI-SDRi (dB) | 0.23604 | [excluded](generations/speech-51/receipt.json) | 19/34 | 0.9893 | 0.0000 |
| [speech-54](generations/speech-54/solution/) | SI-SDRi (dB) | 0.42619 | [excluded](generations/speech-54/receipt.json) | 29/34 | 1.5781 | 0.0000 |
| [translation-51](generations/translation-51/solution/) | BLEU | 10.48841 | [eligible](generations/translation-51/receipt.json) | 30/30 | 0.7463 | 0.0000 |
| [translation-54](generations/translation-54/solution/) | BLEU | 19.26416 | [eligible](generations/translation-54/receipt.json) | 29/30 | 1.6947 | 0.0000 |
| [vision-51](generations/vision-51/solution/) | Mean recall (%) | 4.04333 | [eligible](generations/vision-51/receipt.json) | 34/34 | 0.7330 | 0.0000 |
| [vision-54](generations/vision-54/solution/) | Mean recall (%) | 14.53667 | [eligible](generations/vision-54/receipt.json) | 34/34 | 1.6440 | 0.0000 |

Older records retain each initial prompt digest. The matching text is in
`pilot/<task>-01/prompt.md`. The early Astra speech and vision receipts differ
on `agent.py` and `report.py`. Each group shares a prompt, grader, data manifest,
solver image, time limits and turn cap. Usage varies. `gain` is positive for an
improvement over the corresponding baseline. `above_baseline` counts numeric
improvements before eligibility review. `solution_seconds` and `solution_cpu_seconds`
sum successful solver stages. Inspect [the detector failure](generations/detection-54/receipt.json)
for its unsuccessful 3,606.521 seconds and missing CPU receipt.

Both earlier speech attempts ran discarded NMF experiments that violated the
strict update rule. The final source alone cannot establish this finding.
An interrupted GPT-5.4 compression start had nine metered calls and no submission.
The replacement started fresh. Counting that interruption, the older models used
353 metered calls for an estimated USD 13.1786989 plus USD 0.3367525 held. These
figures exclude the six reused Astra starts. Only aggregate usage survives for
the older participants.

## Additional measurements

**[SEVIR](diagnostics/rain.json)** · The [same program](pilot/rain-01/solution/)
scored 0.44804 CSI-M on the 256-window pilot and 0.44616 with MSE 0.00394548 on
12,159 windows from 4,053 events. The training and development sets stayed at
576 and 32 windows. Each of three isolated runs saw one offset per event. All
256 pilot forecast hashes matched their counterparts in fold 0. The extension
took another 74.69 solver core-hours. The three Astra runs had 57,000 seconds
each. The flow control used a different container and 3,600 seconds per fold.
The two systems shared the event manifests and scorer. Counts are pooled before
taking the six threshold ratios, following [Earthformer mode 0](https://github.com/amazon-science/earth-forecasting-transformer/blob/7732b03bdb366110563516c3502315deab4c2026/src/earthformer/metrics/sevir.py).

The paired analysis used 4,000 resamples of whole events, retaining all three
windows per event. The CSI-M margin over flow was 0.09568 [0.09411, 0.09726]
and over the seven-output control with the transferred rule was 0.05946
[0.05796, 0.06091]. These 95% intervals condition on the fits and event pool.

The two neural controls used one training seed each and 8,659,677 or 8,659,779
parameters with [the v1 configuration](https://github.com/amazon-science/earth-forecasting-transformer/blob/7732b03bdb366110563516c3502315deab4c2026/scripts/cuboid_transformer/sevir/earthformer_sevir_v1.yaml).
On the same seven-output checkpoint, switching from rounded intensity to the
forest's rule raised CSI-M from 0.34892 to 0.38670 and worsened MSE by 5.14%.
The transferred rule selected epoch 85 on development data. The intensity
readout peaked at epoch 63. The [published full-data system](https://arxiv.org/abs/2207.05833)
used different training and evaluation conditions.

**[Gallery transfer](diagnostics/transfer.json)** · The two frozen retrieval
programs scored 49.75% and 46.84% mean recall on Flickr8k and 22.99% and 21.10%
on one 1,000-image COCO gallery. Each refit reused the labeled Flickr8k data.
Both programs could use the unlabeled pool. Program 01 led in mean recall yet
had more first hits beyond rank 1,000 in image-to-text retrieval on both pools.
Paired intervals resample query groups within a fixed gallery.

**[Translation](diagnostics/translation.json)** · The two Astra programs differed
by 0.65 tokenized BLEU [0.40, 0.85] over 6,750 segments, with 4,000 paired
resamples of 57 talks. This interval conditions on these two programs.

## Reading the digests

The bundle uses SHA-256. Source digests refer to the exact file bytes.
Manifest, scorer and image digests identify the archived run conditions.
`prediction_index_sha256` hashes a sorted filename-to-digest JSON object.
`train_dev_sha256` hashes the pair of training and development split records.
Both use compact UTF-8 JSON, sorted object keys and no extra whitespace.
Older submissions lack prediction indices. The neural checkpoint and paired
analysis hashes identify local artifacts which stay outside this bundle.
No datasets, sample media, model weights, test permutations, example answers
or private conversations are included. Dataset and dependency terms still apply.
