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
  <a href="benchmark/suites/ml-classics/METHODS.md">Protocol</a> &nbsp;·&nbsp;
  <a href="#quickstart">Quickstart</a> &nbsp;·&nbsp;
  <a href="#citation">Citation</a>
</p>

<p align="center">
<a href="tasks/translation/README.md"><img width="16.6%" src="docs/figures/translation.webp" alt="Translation"></a><a href="tasks/rain/README.md"><img width="16.6%" src="docs/figures/rain.webp" alt="Radar nowcasting"></a><a href="tasks/vision/README.md"><img width="16.6%" src="docs/figures/vision.webp" alt="Retrieval"></a><a href="tasks/speech/README.md"><img width="16.6%" src="docs/figures/speech.webp" alt="Speech separation"></a><a href="tasks/detection/README.md"><img width="16.6%" src="docs/figures/detection.webp" alt="Object detection"></a><a href="tasks/compression/README.md"><img width="16.6%" src="docs/figures/compression.svg" alt="Compression"></a>
</p>

**ML Classics** evaluates the algorithms AI agents write for [six machine learning tasks](benchmark/tasks). An agent has three hours per task to experiment and submit a program, including any parameters it fits. An independent evaluator runs the program on hidden data.

The agent may be a neural network. Its programs can learn from data. The [rules](benchmark/suites/ml-classics/participant.md) exclude neural networks and gradient descent throughout development, fitting and inference.

**[ML Classics 0.4.0 · Research Preview](benchmark/README.md)** — Run all six tasks with your own [Harbor agent](#quickstart).

## Results

**[December Research Preview](docs/RESULTS.md) · Both waves**

Each model had two independent starts on each task. Of 108 attempts, 106 produced a program, 99 received a score and 93 qualified for comparison.

| Model | [IWSLT14](tasks/translation/README.md)<br><sub>BLEU ↑</sub> | [SEVIR](tasks/rain/README.md)<br><sub>CSI-M ↑</sub> | [Flickr8k](tasks/vision/README.md)<br><sub>Mean recall (%) ↑</sub> | [Libri2Mix](tasks/speech/README.md)<br><sub>SI-SDRi (dB) ↑</sub> | [VOC 2007](tasks/detection/README.md)<br><sub>mAP (%) ↑</sub> | [enwik8](tasks/compression/README.md)<br><sub>Bits per byte ↓</sub> |
|:--|--:|--:|--:|--:|--:|--:|
| GPT-6.3 Astra | 32.86 (2/2) | 0.45390 (2/2) | 48.45 (2/2) | 10.174 (2/2) | 49.87 (2/2) | 1.270053 (2/2) |
| Claude Opus 5.6 | 31.06 (2/2) | 0.44320 (2/2) | 44.47 (2/2) | 4.861 (1/2) | 45.63 (2/2) | refused / refused |
| Gemini 4 Carbon | 28.93 (2/2) | 0.43252 (2/2) | 30.18 (2/2) | 3.347 (2/2) | oom / oom | 1.751450 (2/2) |
| GPT-6 Luna | 20.15 (1/2) | 0.36578 (2/2) | 14.38 (1/2) | 1.052 (2/2) | 7.02 (1/2) | 1.795212 (2/2) |
| DeepSeek V4.1 Flash 1214 | 23.00 (2/2) | 0.38441 (2/2) | 21.41 (2/2) | 2.937 (2/2) | 4.73 (2/2) | 1.503406 (1/2) |
| Claude Haiku 5.5 | 26.29 (2/2) | 0.37529 (2/2) | 26.67 (2/2) | 1.574 (2/2) | 7.82 (2/2) | excluded / excluded |
| MiniMax M4 | 16.33 (2/2) | 0.38875 (2/2) | 14.29 (2/2) | 0.718 (2/2) | 1.93 (1/2) | 1.803001 (2/2) |
| Qwen4-Max | 23.03 (2/2) | 0.38831 (2/2) | 12.95 (1/2) | 2.087 (2/2) | 10.53 (2/2) | 1.931577 (2/2) |
| Gemini Helium | 29.85 (2/2) | 0.42377 (2/2) | 37.06 (2/2) | 3.502 (2/2) | 15.59 (1/2) | 1.527128 (1/2) |
| Baseline | 24.82 | 0.34961 | 11.74 | 1.453 | 8.69 | 1.986532 |

Each cell shows the mean of two eligible scores (2/2), a single eligible score (1/2), or both outcomes in order. These results span [two earlier preview versions](docs/RESULTS.md#study-conditions). We plan to rerun the comparison under one protocol.

[Interactive results](https://heuristicml.org/?snapshot=s-894ea56b63bd6af5c773a91e#/results/models) · [CSV](results/snapshots/s-894ea56b63bd6af5c773a91e/trials.csv) · [JSON](results/snapshots/s-894ea56b63bd6af5c773a91e/results.json) · [Eligibility](docs/ELIGIBILITY.md) · [Study details](docs/RESULTS.md)

## Quickstart

After [setting up Docker, Harbor and the task data](benchmark/README.md#prepare-a-public-deployment), run a task from the repository root with your agent and model.

```sh
harbor run -p benchmark/tasks/translation -a "$AGENT" -m "$MODEL"
```

- [Try a small example](benchmark/README.md#try-one-job) without a model key or dataset.
- [Run a fixed program](benchmark/README.md#prepare-a-public-deployment) or [contribute a task](benchmark/TASKS.md).
- [Verify the December results](docs/RESULTS.md#verify-the-records) or [replay a submission](docs/VERIFY.md#3-replay-a-published-timed-trial).

<a name="verify-the-records"></a>

## Citation

Cite the [software release](CITATION.cff) and the [datasets](DATA.md#dataset-citations) you use. For the December results, also cite the [published snapshot](https://heuristicml.org/api/v1/snapshots/s-894ea56b63bd6af5c773a91e) and the protocol recorded for each trial.

```bibtex
@software{heuristicml2026,
  author  = {{HeuristicML Contributors}},
  title   = {{HeuristicML}: Replaying the History of Machine Learning with AI Agents},
  version = {0.4.0-preview.1},
  year    = {2027},
  url     = {https://github.com/HeuristicML/HeuristicML}
}
```

[Docs](docs/README.md) · [Contributing](CONTRIBUTING.md) · [Data](DATA.md) · [Security](SECURITY.md) · [Apache 2.0](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
