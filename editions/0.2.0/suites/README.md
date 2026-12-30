# ML Classics v0.2

One assignment spans six established tasks. The author chooses the algorithm and the source to submit. The evaluator rebuilds it from scratch. Both neural networks and gradient descent are excluded throughout development of the solution, including discarded fits.

[Programs and results](../trials/README.md) · [Native scores and trial status](ml-classics/results.csv) · [JSON results](ml-classics/results.json) · [Field definitions](ml-classics/INTERFACE.md) · [Frozen configuration](ml-classics/freeze.json) · [How to check the results](../docs/VERIFY.md)

| Task and prompt | What is hidden during development | Native grade |
|---|---|---|
| [German to English translation](../tasks/translation/README.md) · [prompt](ml-classics/prompts/translation.md) | 6,750 TED segments across 57 talks | Corpus BLEU ↑ |
| [Radar nowcasting](../tasks/rain/README.md) · [prompt](ml-classics/prompts/rain.md) | 256 histories, each from a distinct weather event | CSI-M ↑ and normalized MSE ↓ |
| [Bidirectional retrieval](../tasks/vision/README.md) · [prompt](ml-classics/prompts/vision.md) | 1,000 photographs, 5,000 captions and their mapping | Mean recall at 1, 5 and 10 (%) ↑ |
| [Speech separation](../tasks/speech/README.md) · [prompt](ml-classics/prompts/speech.md) | 3,000 two-speaker recordings and source references | Whole-utterance SI-SDR improvement (dB) ↑ |
| [Object detection](../tasks/detection/README.md) · [prompt](ml-classics/prompts/detection.md) | 4,952 images with 20 object classes | VOC07 11-point mAP (%) ↑ |
| [Lossless compression](../tasks/compression/README.md) · [prompt](ml-classics/prompts/compression.md) | One 100,000,000-byte document | Bits per input byte ↓ with exact recovery |

Test inputs become visible only to the selected program during independent replay. The judge keeps references private. The decoder receives only the compressed archive. The [full protocol](ml-classics/METHODS.md) specifies allowed information and the three-hour development budget. Each author gets two independent starts per task. The [historical pilot](../evidence/README.md) used different prompts and budgets. Its full radar replay is a separate extension.

## Read one trial

For a published trial ID in the CSV, open the corresponding directory under [trials](../trials/). The receipt lists per-turn operations and timing, nominations at up to four checkpoints, model usage and failure status. A delivered program also has an eligibility review, a source digest and its selected files. A scored program has the native breakdown in `metrics.json`. Keep a result marked disputed or excluded out of the eligible comparison even if the grade is high.

## Compare your run

Record your exact version, model setting, fingerprint and host. The [operator guide](../docs/OPERATORS.md) and [key-free example](../examples/participant/README.md) cover independent runs. Inspect [data conditions](../DATA.md) before enabling a provider. The suite has no combined score. The results are descriptive, with limited precision over independent starts.
