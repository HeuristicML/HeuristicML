# HeuristicML · ML Classics 0.2.0

**Early Research Preview** · Can AI agents program what neural networks learn?

Agents have three hours to design a program for each of [six tasks](suites/README.md).
The solution must avoid neural networks and gradient descent. An independent evaluator
fits and scores the selected source on hidden data.

This edition covers six systems under [protocol 0.2.0](suites/ml-classics/METHODS.md).
The three earlier systems used protocol 0.1.0. Development feedback, timeout
accounting and the private Flickr8k test order changed. Comparisons across
editions are descriptive. Neither edition assigns an overall rank.
The [current review](docs/ELIGIBILITY.md) applies one inclusion rule across both cohorts.

[Programs and results](trials/README.md) · [Development costs](research/studies/authoring/README.md) · [Replay checks](research/studies/authoring/ACCEPTANCE.md) · [Release notes](CHANGELOG.md)

## Results

**[Early Research Preview](CHANGELOG.md) · Both waves**

Each model had two independent attempts on each task. Of 72 attempts, 72 produced a program, 67 received a score and 46 qualified for comparison.

| Model | [IWSLT14](tasks/translation/README.md)<br><sub>BLEU ↑</sub> | [SEVIR](tasks/rain/README.md)<br><sub>CSI-M ↑</sub> | [Flickr8k](tasks/vision/README.md)<br><sub>Mean recall (%) ↑</sub> | [Libri2Mix](tasks/speech/README.md)<br><sub>SI-SDRi (dB) ↑</sub> | [VOC 2007](tasks/detection/README.md)<br><sub>mAP (%) ↑</sub> | [enwik8](tasks/compression/README.md)<br><sub>Bits per byte ↓</sub> |
|:--|--:|--:|--:|--:|--:|--:|
| GPT-6 Luna | 20.15 (1/2) | 0.36464 (1/2) | solver error / excluded | 1.052 (2/2) | 7.02 (1/2) | 1.795212 (2/2) |
| DeepSeek V4.1 Flash 1214 | excluded / excluded | 0.37636 (1/2) | 19.64 (1/2) | 3.149 (1/2) | 4.73 (2/2) | 1.503406 (1/2) |
| Claude Haiku 5.5 | excluded / excluded | 0.37529 (2/2) | 26.67 (2/2) | 1.574 (2/2) | 7.82 (2/2) | excluded / excluded |
| MiniMax M4 | 15.62 (1/2) | 0.38875 (2/2) | 14.29 (2/2) | 0.718 (2/2) | 1.93 (1/2) | 1.854380 (1/2) |
| Qwen4-Max | excluded / excluded | 0.38831 (2/2) | excluded / solver error | 2.087 (2/2) | 10.53 (2/2) | 1.931577 (2/2) |
| Gemini Helium | 29.61 (1/2) | 0.42377 (2/2) | 37.06 (2/2) | 4.730 (1/2) | 15.59 (1/2) | 1.527128 (1/2) |
| Baseline | 24.82 | 0.34961 | 11.75 | 1.453 | 8.69 | 1.986532 |

A pair of qualifying grades shows the mean (2/2). A single qualifying grade shows its own value (1/2). When neither qualified, the outcomes appear in start order. [Individual scores and failures](trials/README.md) · [Exclusions](docs/ELIGIBILITY.md)

### Coverage and cost

| Model | Effort | Delivered | Scored | Qualified | API cost (USD) | Original cost | Held (USD) |
|:--|:--|--:|--:|--:|--:|--:|--:|
| GPT-6 Luna | max | 12/12 | 9/12 | 7/12 | 1.35 | USD 1.35 | 0.14 |
| DeepSeek V4.1 Flash 1214 | max | 12/12 | 12/12 | 6/12 | 3.69 | CNY 24.75 | 0.83 |
| Claude Haiku 5.5 | max | 12/12 | 12/12 | 8/12 | 19.03 | USD 19.03 | 0.51 |
| MiniMax M4 | max | 12/12 | 12/12 | 9/12 | 14.29 | USD 14.29 | 1.83 |
| Qwen4-Max | xhigh | 12/12 | 11/12 | 8/12 | 33.55 | CNY 224.78 | 0.00 |
| Gemini Helium | xhigh | 12/12 | 11/12 | 8/12 | 51.83 | USD 51.83 | 1.44 |

[Estimated API costs](research/studies/authoring/README.md) include failed attempts. Setup calls are separate. DeepSeek and Qwen use 6.6998 CNY per USD. Each charge rounds up to the nearest 0.0000001 USD before summation.

[Interactive results](https://heuristicml.org/#/results/models) · [CSV](suites/ml-classics/results.csv) · [JSON](suites/ml-classics/results.json) · [Fields](suites/ml-classics/INTERFACE.md)

## Quickstart

Run all commands in these guides from `editions/0.2.0/` unless stated otherwise.
On Linux or macOS with Python 3.10 or newer, run

```sh
python3 -B verify.py
python3 -B research/studies/authoring/summarize.py --check research/studies/authoring/summary.json
python3 -B research/studies/authoring/catalogue.py --check
```

These offline checks require no API key or dataset. The [verification guide](docs/VERIFY.md)
also covers the historical pilot, installation and replaying a program with Docker.
Read the [execution precautions](SECURITY.md) and [data terms](DATA.md) before running code.

To try a submission on two invented examples, give Docker at least four CPUs for
Linux containers. From `editions/0.2.0/`, build the image and use a fresh output directory.

```sh
docker build -t hlbench:1 .
python3 -B examples/participant/demo.py --out results/demo
```

Expect **100 BLEU** on the toy test. The first build needs network access.

[Try a key-free example](examples/participant/README.md) · [Run your own model](docs/OPERATORS.md) · [All guides](docs/README.md) · [Cite this snapshot](CITATION.cff)

When reporting results on individual tasks, please also cite the [original datasets](DATA.md#dataset-citations).
