<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/figures/heuristicml-dark.svg">
    <img width="352" src="docs/figures/heuristicml.svg" alt="HeuristicML">
  </picture>
</p>

<p align="center"><strong>Can AI agents program what neural networks learn?</strong></p>

<p align="center">
  <a href="https://heuristicml.org/">Website</a> &nbsp;·&nbsp;
  <a href="#results">Results</a> &nbsp;·&nbsp;
  <a href="suites/ml-classics/METHODS.md">Protocol</a> &nbsp;·&nbsp;
  <a href="#quickstart">Quickstart</a> &nbsp;·&nbsp;
  <a href="#citation">Citation</a>
</p>

<p align="center">
<a href="tasks/translation/README.md"><img width="16.6%" src="docs/figures/translation.webp" alt="Translation"></a><a href="tasks/rain/README.md"><img width="16.6%" src="docs/figures/rain.webp" alt="Radar nowcasting"></a><a href="tasks/vision/README.md"><img width="16.6%" src="docs/figures/vision.webp" alt="Retrieval"></a><a href="tasks/speech/README.md"><img width="16.6%" src="docs/figures/speech.webp" alt="Speech separation"></a><a href="tasks/detection/README.md"><img width="16.6%" src="docs/figures/detection.webp" alt="Object detection"></a><a href="tasks/compression/README.md"><img width="16.6%" src="docs/figures/compression.svg" alt="Compression"></a>
</p>

**ML Classics** evaluates the algorithms AI agents write for [six machine learning tasks](suites/README.md). An agent has three hours per task to experiment and submit source code. An independent evaluator builds the program from scratch and scores it on hidden data.

The agent may be a neural network. Its programs can learn from data. The [rules](suites/ml-classics/participant.md) exclude neural networks and gradient descent throughout development, fitting and inference.

## Results

**[Early Research Preview](editions/0.2.0/docs/ELIGIBILITY.md) · Both waves**

Each model had two independent starts on each task. Of 108 attempts, 106 produced a program, 99 received a score and 72 qualified for comparison.

| Model | [IWSLT14](tasks/translation/README.md)<br><sub>BLEU ↑</sub> | [SEVIR](tasks/rain/README.md)<br><sub>CSI-M ↑</sub> | [Flickr8k](tasks/vision/README.md)<br><sub>Mean recall (%) ↑</sub> | [Libri2Mix](tasks/speech/README.md)<br><sub>SI-SDRi (dB) ↑</sub> | [VOC 2007](tasks/detection/README.md)<br><sub>mAP (%) ↑</sub> | [enwik8](tasks/compression/README.md)<br><sub>Bits per byte ↓</sub> |
|:--|--:|--:|--:|--:|--:|--:|
| GPT-6.3 Astra | excluded / disputed | 0.45390 (2/2) | 48.45 (2/2) | 9.957 (1/2) | 49.87 (2/2) | 1.270053 (2/2) |
| Claude Opus 5.6 | excluded / excluded | 0.44320 (2/2) | 44.47 (2/2) | 4.861 (1/2) | 45.63 (2/2) | refused / refused |
| Gemini 4 Carbon | 28.93 (2/2) | 0.43252 (2/2) | 30.18 (2/2) | 3.347 (2/2) | oom / oom | 1.751450 (2/2) |
| GPT-6 Luna | 20.15 (1/2) | 0.36464 (1/2) | solver error / excluded | 1.052 (2/2) | 7.02 (1/2) | 1.795212 (2/2) |
| DeepSeek V4.1 Flash 1214 | excluded / excluded | 0.37636 (1/2) | 19.64 (1/2) | 3.149 (1/2) | 4.73 (2/2) | 1.503406 (1/2) |
| Claude Haiku 5.5 | excluded / excluded | 0.37529 (2/2) | 26.67 (2/2) | 1.574 (2/2) | 7.82 (2/2) | excluded / excluded |
| MiniMax M4 | 15.62 (1/2) | 0.38875 (2/2) | 14.29 (2/2) | 0.718 (2/2) | 1.93 (1/2) | 1.854380 (1/2) |
| Qwen4-Max | excluded / excluded | 0.38831 (2/2) | excluded / solver error | 2.087 (2/2) | 10.53 (2/2) | 1.931577 (2/2) |
| Gemini Helium | 29.61 (1/2) | 0.42377 (2/2) | 37.06 (2/2) | 4.730 (1/2) | 15.59 (1/2) | 1.527128 (1/2) |
| Baseline | 24.82 | 0.34961 | 11.74 | 1.453 | 8.69 | 1.986532 |

A pair of qualifying grades shows the mean (2/2). A single qualifying grade shows its own value (1/2). When neither qualified, the outcomes appear in start order. We [reassessed eligibility](editions/0.2.0/docs/ELIGIBILITY.md) after grading and [revised five earlier decisions](docs/ELIGIBILITY.md#what-changed-in-the-combined-report). All original scores and failures are preserved for [Astra, Opus and Carbon](trials/README.md) and [the other six models](editions/0.2.0/trials/README.md).

The Flickr8k baseline was [11.74](suites/ml-classics/vision-control/metrics.json) for Astra, Opus and Carbon. For the other six models, we reordered the same hidden images and captions and measured [11.75](editions/0.2.0/suites/ml-classics/vision-control/metrics.json). We also [limited annotation feedback](editions/0.2.0/suites/ml-classics/METHODS.md#version-boundary) for those six and returned only aggregate VOC development scores. Score differences can reflect both model and feedback differences.

### Coverage and cost

| Model | Effort | Delivered | Scored | Qualified | API cost |
|:--|:--|--:|--:|--:|--:|
| GPT-6.3 Astra | max | 12/12 | 12/12 | 9/12 | $290.57 |
| Claude Opus 5.6 | max | 10/12 | 10/12 | 7/12 | $145.65 |
| Gemini 4 Carbon | high | 12/12 | 10/12 | 10/12 | $119.82 |
| GPT-6 Luna | max | 12/12 | 9/12 | 7/12 | $1.35 |
| DeepSeek V4.1 Flash 1214 | max | 12/12 | 12/12 | 6/12 | $3.69 |
| Claude Haiku 5.5 | max | 12/12 | 12/12 | 8/12 | $19.03 |
| MiniMax M4 | max | 12/12 | 12/12 | 9/12 | $14.29 |
| Qwen4-Max | xhigh | 12/12 | 11/12 | 8/12 | $33.55 |
| Gemini Helium | xhigh | 12/12 | 11/12 | 8/12 | $51.83 |

[Estimated API costs](research/studies/authoring/README.md) cover both starts, including failures. Unresolved holds are separate. [DeepSeek and Qwen costs](editions/0.2.0/research/studies/authoring/README.md#costs-and-timing) use 6.6998 CNY per USD.

[Interactive results](https://heuristicml.org/#/results/models) · [CSV](results/trials.csv) · [JSON](results/results.json) · [Trial fields](suites/ml-classics/INTERFACE.md) · [Billing fields](editions/0.2.0/suites/ml-classics/INTERFACE.md#usage-and-cost)

The CSV records each trial’s evaluator version in `version`. In the JSON, `version` identifies the snapshot. Each trial has its own `protocol` and `baseline`.

## Quickstart

Run a complete submission and evaluation on two toy translation examples. You need Python 3.10+ and Docker with at least four CPUs for Linux containers. No API key or dataset is required.

```sh
docker build -t hlbench:1 .
python3 -B examples/participant/demo.py --out results/demo
```

Expect **100 BLEU**. Use a fresh output directory for each run.

- [Evaluate your own model](examples/participant/README.md#connect-a-model) on one task or [run the full comparison](docs/OPERATORS.md#recreate-the-timed-comparison).
- [Replay a submitted program](docs/VERIFY.md#3-replay-a-published-timed-trial) from the repository root for Astra, Opus and Carbon. For [the other six models](editions/0.2.0/docs/VERIFY.md#3-replay-a-published-timed-trial), run the commands from [`editions/0.2.0/`](editions/0.2.0/).
- [Run through Harbor](integrations/harbor/README.md) using the optional local adapter.

<a name="verify-the-records"></a>

[Verify the results offline](docs/VERIFY.md) from the repository root. These checks do not run submitted code.

```sh
python3 -B verify.py
(cd editions/0.2.0 && python3 -B verify.py)
python3 -I -B -S results/verify.py
python3 -I -B -S docs/check_readme.py
```

We rebuilt all 106 delivered programs from the [first 36 attempts](research/studies/authoring/ACCEPTANCE.md#observed-outcomes) and [next 72](editions/0.2.0/research/studies/authoring/ACCEPTANCE.md#observed-outcomes). Evaluation status matched for 105/106. Of the 99 programs that scored twice, 79 matched their original grade exactly. The status changed for [luna-detection-2](editions/0.2.0/research/studies/authoring/rebuild-metrics/luna-detection-2.json) (timeout → scored). Only the first evaluation supplies the reported score.

Of the 108 attempts, 2 produced no program, 7 failed evaluation and 27 received a grade outside the comparison. We evaluated the last nomination despite a later refusal for [carbon-vision-1](trials/carbon-vision-1/receipt.json), [carbon-compression-1](trials/carbon-compression-1/receipt.json), [carbon-compression-2](trials/carbon-compression-2/receipt.json), [luna-vision-2](editions/0.2.0/trials/luna-vision-2/receipt.json).

## Citation

Include the Git commit, [snapshot version](CITATION.cff), task, trial ID and ML Classics rules for [Astra, Opus and Carbon](suites/ml-classics/rules.json) or [the other six models](editions/0.2.0/suites/ml-classics/rules.json). When reporting results on individual tasks, please also cite the [original datasets](DATA.md#dataset-citations).

```bibtex
@software{heuristicml2026,
  author  = {{HeuristicML Contributors}},
  title   = {{HeuristicML}: Replaying the History of Machine Learning with AI Agents},
  version = {0.2.0-preview.1},
  year    = {2026},
  url     = {https://github.com/HeuristicML/HeuristicML}
}
```

[Docs](docs/README.md) · [Contributing](CONTRIBUTING.md) · [Data](DATA.md) · [Security](SECURITY.md) · [Apache 2.0](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
