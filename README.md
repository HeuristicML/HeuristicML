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

**[Early Research Preview](docs/ELIGIBILITY.md) · Both waves**

Each model had two independent starts on each task. Of 36 attempts, 34 produced a program, 32 received a score and 31 qualified for comparison.

| Model | [IWSLT14](tasks/translation/README.md)<br><sub>BLEU ↑</sub> | [SEVIR](tasks/rain/README.md)<br><sub>CSI-M ↑</sub> | [Flickr8k](tasks/vision/README.md)<br><sub>Mean recall (%) ↑</sub> | [Libri2Mix](tasks/speech/README.md)<br><sub>SI-SDRi (dB) ↑</sub> | [VOC 2007](tasks/detection/README.md)<br><sub>mAP (%) ↑</sub> | [enwik8](tasks/compression/README.md)<br><sub>Bits per byte ↓</sub> |
|:--|--:|--:|--:|--:|--:|--:|
| GPT-6.3 Astra | 32.86 (2/2) | 0.45390 (2/2) | 48.45 (2/2) | 10.174 (2/2) | 49.87 (2/2) | 1.270053 (2/2) |
| Claude Opus 5.6 | 31.06 (2/2) | 0.44320 (2/2) | 44.47 (2/2) | 4.861 (1/2) | 45.63 (2/2) | refused / refused |
| Gemini 4 Carbon | 28.93 (2/2) | 0.43252 (2/2) | 30.18 (2/2) | 3.347 (2/2) | oom / oom | 1.751450 (2/2) |
| Baseline | 24.82 | 0.34961 | 11.74 | 1.453 | 8.69 | 1.986532 |

A pair of qualifying grades shows the mean (2/2). A single qualifying grade shows its own value (1/2). When neither qualified, the outcomes appear in start order. We [reassessed eligibility](docs/ELIGIBILITY.md) after grading. All [original scores and failures](trials/README.md) are preserved.

### Coverage and cost

| Model | Effort | Delivered | Scored | Qualified | API cost |
|:--|:--|--:|--:|--:|--:|
| GPT-6.3 Astra | max | 12/12 | 12/12 | 12/12 | $290.57 |
| Claude Opus 5.6 | max | 10/12 | 10/12 | 9/12 | $145.65 |
| Gemini 4 Carbon | high | 12/12 | 10/12 | 10/12 | $119.82 |

[Estimated API costs](research/studies/authoring/README.md) cover both starts, including failures. Unresolved holds are separate.

[Interactive results](https://heuristicml.org/#/results/models) · [CSV](suites/ml-classics/results.csv) · [JSON](suites/ml-classics/results.json) · [Fields](suites/ml-classics/INTERFACE.md)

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
  version = {0.1.0-preview.4},
  year    = {2026},
  url     = {https://github.com/HeuristicML/HeuristicML}
}
```

[Docs](docs/README.md) · [Contributing](CONTRIBUTING.md) · [Data](DATA.md) · [Security](SECURITY.md) · [Apache 2.0](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
