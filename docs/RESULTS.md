# December Research Preview

[Results table](../README.md#results) · [Eligibility](ELIGIBILITY.md) · [Trial data](../results/snapshots/s-894ea56b63bd6af5c773a91e/trials.csv) · [JSON](../results/snapshots/s-894ea56b63bd6af5c773a91e/results.json)

Nine models attempted six tasks twice. The table reports the original scores of programs that passed method review. A valid zero counts. The [first three models](../trials/README.md) and [other six models](../editions/0.2.0/trials/README.md) retain their original programs and evaluation records.

## Study conditions

The two groups ran under ML Classics [0.1.0](../suites/ml-classics/METHODS.md) and [0.2.0](../editions/0.2.0/suites/ml-classics/METHODS.md). Treat comparisons across groups as descriptive. The [0.4.0 evaluator](../benchmark/README.md) is available for new runs. In particular, its compression metric counts the submission as well as the archive. The December score counts only the archive.

The Flickr8k baseline was [11.74](../suites/ml-classics/vision-control/metrics.json) for Astra, Opus and Carbon. For the other six models, we reordered the same hidden images and captions and measured [11.75](../editions/0.2.0/suites/ml-classics/vision-control/metrics.json). We also [limited annotation feedback](../editions/0.2.0/suites/ml-classics/METHODS.md#version-boundary) for those six and returned only aggregate VOC development scores. Score differences can reflect both model and feedback differences.

## Coverage and cost

| Model | Effort | Delivered | Scored | Qualified | API cost |
|:--|:--|--:|--:|--:|--:|
| GPT-6.3 Astra | max | 12/12 | 12/12 | 12/12 | $290.57 |
| Claude Opus 5.6 | max | 10/12 | 10/12 | 9/12 | $145.65 |
| Gemini 4 Carbon | high | 12/12 | 10/12 | 10/12 | $119.82 |
| GPT-6 Luna | max | 12/12 | 9/12 | 9/12 | $1.35 |
| DeepSeek V4.1 Flash 1214 | max | 12/12 | 12/12 | 11/12 | $3.69 |
| Claude Haiku 5.5 | max | 12/12 | 12/12 | 10/12 | $19.03 |
| MiniMax M4 | max | 12/12 | 12/12 | 11/12 | $14.29 |
| Qwen4-Max | xhigh | 12/12 | 11/12 | 11/12 | $33.55 |
| Gemini Helium | xhigh | 12/12 | 11/12 | 10/12 | $51.83 |

[Estimated API costs](../research/studies/authoring/README.md) cover both starts, including failures. Unresolved holds are separate. [DeepSeek and Qwen costs](../editions/0.2.0/research/studies/authoring/README.md#costs-and-timing) use 6.6998 CNY per USD.

The CSV records each trial’s evaluator version in `version`. In the JSON, `version` identifies the snapshot. Each trial has its own `protocol` and `baseline`.

[Trial fields](../suites/ml-classics/INTERFACE.md) · [Billing fields](../editions/0.2.0/suites/ml-classics/INTERFACE.md#usage-and-cost)

## Verify the records

Run these offline checks from the repository root. The first three commands verify the original records and combined export. The last one also checks the [subsequent eligibility correction](ELIGIBILITY.md) and both tables against the pinned downloads.

```sh
python3 -B verify.py
(cd editions/0.2.0 && python3 -B verify.py)
python3 -I -B -S results/verify.py
python3 -I -B -S docs/check_readme.py
```

We rebuilt all 106 delivered programs from the [first 36 attempts](../research/studies/authoring/ACCEPTANCE.md#observed-outcomes) and [next 72](../editions/0.2.0/research/studies/authoring/ACCEPTANCE.md#observed-outcomes). Evaluation status matched for 105/106. Of the 99 programs that scored twice, 79 matched their original grade exactly. The status changed for [luna-detection-2](../editions/0.2.0/research/studies/authoring/rebuild-metrics/luna-detection-2.json) (timeout → scored). Only the first evaluation supplies the reported score.

Of the 108 attempts, 2 produced no program, 7 failed evaluation and 6 received a grade outside the comparison. We evaluated the last nomination despite a later refusal for [carbon-vision-1](../trials/carbon-vision-1/receipt.json), [carbon-compression-1](../trials/carbon-compression-1/receipt.json), [carbon-compression-2](../trials/carbon-compression-2/receipt.json), [luna-vision-2](../editions/0.2.0/trials/luna-vision-2/receipt.json).

See the [first cohort](VERIFY.md#3-replay-a-published-timed-trial) and [second cohort](../editions/0.2.0/docs/VERIFY.md#3-replay-a-published-timed-trial) for replay instructions. The [earlier Harbor adapter](../integrations/harbor/README.md) is available for those versions.
