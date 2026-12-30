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

**[Early Research Preview](CHANGELOG.md) · Wave 1 of 2**

Each model had one attempt per task. Of 18 attempts, 17 produced a program, 16 received a score and 14 qualified for comparison.

| Model | [IWSLT14](tasks/translation/README.md "Translation")<br><sub>BLEU ↑</sub> | [SEVIR](tasks/rain/README.md "Nowcasting")<br><sub>CSI-M ↑</sub> | [Flickr8k](tasks/vision/README.md "Retrieval")<br><sub>Mean recall (%) ↑</sub> | [Libri2Mix](tasks/speech/README.md "Separation")<br><sub>SI-SDRi (dB) ↑</sub> | [VOC 2007](tasks/detection/README.md "Detection")<br><sub>mAP@0.5 (%) ↑</sub> | [enwik8](tasks/compression/README.md "Compression")<br><sub>bits/byte ↓</sub> |
|:--|--:|--:|--:|--:|--:|--:|
| GPT-6.3 Astra | [32.97](trials/astra-translation-1/metrics.json) | [0.45517](trials/astra-rain-1/metrics.json) | [47.85](trials/astra-vision-1/metrics.json) | [10.39](trials/astra-speech-1/metrics.json) | [50.61](trials/astra-detection-1/metrics.json) | [1.30235](trials/astra-compression-1/metrics.json) |
| Claude Opus 5.6 | [31.89](trials/opus-translation-1/metrics.json) | [0.44207](trials/opus-rain-1/metrics.json) | [Excluded](trials/opus-vision-1/receipt.json) | [4.86](trials/opus-speech-1/metrics.json) | [Excluded](trials/opus-detection-1/receipt.json) | [Refused](trials/opus-compression-1/receipt.json) |
| Gemini 4 Carbon | [28.97](trials/carbon-translation-1/metrics.json) | [0.42846](trials/carbon-rain-1/metrics.json) | [28.49](trials/carbon-vision-1/metrics.json) | [3.41](trials/carbon-speech-1/metrics.json) | [OOM](trials/carbon-detection-1/receipt.json) | [1.90816](trials/carbon-compression-1/metrics.json) |
| *Baseline* | 24.82 | 0.34961 | 11.74 | 1.45 | 8.69 | 1.98653 |

Opus received individual labels on Flickr8k and trained on validation images on VOC. Both scores were [excluded](docs/ELIGIBILITY.md). Carbon’s detector ran out of memory (OOM) and also failed review. Opus declined enwik8 before submitting code.

### Coverage and cost

| Model | Effort | Delivered | Scored | Qualified | API cost |
|:--|:--|--:|--:|--:|--:|
| GPT-6.3 Astra | max | 6/6 | 6/6 | 6/6 | $132.27 |
| Claude Opus 5.6 | max | 5/6 | 5/6 | 3/6 | $71.40 |
| Gemini 4 Carbon | high | 6/6 | 5/6 | 5/6 | $56.55 |

[API cost](research/studies/authoring/README.md) estimates include metered calls across all six attempts per model, including failures. Unconfirmed charges are listed separately.

**[Reproduction check](research/studies/authoring/ACCEPTANCE.md#observed-outcomes).** We rebuilt and reran all 17 submitted programs. Of the 16 that scored twice, 13 matched their original scores exactly. Opus scores changed on IWSLT14, SEVIR and VOC 2007. Carbon’s detector ran out of memory both times. The tables retain the original scores and exclusions.

[Interactive results](https://heuristicml.org/#/results/models) · [Programs and reviews](trials/README.md) · [Full plan CSV](suites/ml-classics/results.csv) · [Results JSON](suites/ml-classics/results.json) · [Field definitions](suites/ml-classics/INTERFACE.md)

The [website CSV](https://heuristicml.org/data/trials.csv) contains the 18 first starts. The repository also lists 18 second starts as `planned`. Match the two tables by trial ID.

## Quickstart

Run a complete submission and evaluation on two toy translation examples. You need Python 3.10+ and Docker. No API key or dataset is required.

```sh
docker build -t hlbench:1 .
python3 -B examples/participant/demo.py --out results/demo
```

Expect **100 BLEU**. Use a fresh output directory for each run.

- [Evaluate your own model](examples/participant/README.md#connect-a-model) on one task or [run the full comparison](docs/OPERATORS.md#recreate-the-timed-comparison).
- [Replay a submitted program](docs/VERIFY.md#3-replay-a-published-timed-trial) with the original evaluator.
- [Run through Harbor](integrations/harbor/README.md) using the optional local adapter.

[Verify the results offline](docs/VERIFY.md) with `python3 -B verify.py`.

## Citation

Include the Git commit, [snapshot version](CITATION.cff), [ML Classics protocol 0.1.0](suites/ml-classics/rules.json), task and trial ID. When reporting results on individual tasks, please also cite the [original datasets](DATA.md#dataset-citations).

```bibtex
@software{heuristicml2026,
  author  = {{HeuristicML Contributors}},
  title   = {{HeuristicML}: Replaying the History of Machine Learning with AI Agents},
  version = {0.1.0-preview.2},
  year    = {2026},
  url     = {https://github.com/HeuristicML/HeuristicML}
}
```

[Docs](docs/README.md) · [Contributing](CONTRIBUTING.md) · [Data](DATA.md) · [Security](SECURITY.md) · [Apache 2.0](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
