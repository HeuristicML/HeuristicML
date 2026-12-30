# Libri2Mix two-speaker separation

Recover two voices from each of 3,000 single-channel mixtures. **Higher is better on mean whole-utterance SI-SDR improvement (dB).** Each output channel should follow one speaker through the recording, even when their pitches cross.

[Three-hour ML Classics protocol](../../suites/ml-classics/METHODS.md) · [Task instructions](instruction.md) · [Results](../../suites/ml-classics/results.json)

## Replay and listen

Review [attribution and audio handling](../../DATA.md) and build the [quickstart image](../../README.md). From the repository root, use fresh output directories. The default [OpenSLR](https://www.openslr.org/12/) archives total about 6.5 GiB, before extraction, rendered WAVs and replay outputs.

```sh
python3 -m hlbench prepare speech --scale pilot
python3 -m hlbench evaluate speech --data data/speech/pilot \
  --solution tasks/speech/baseline --out results/speech-control
python3 -m hlbench evaluate speech --data data/speech/pilot \
  --solution evidence/pilot/speech-01/solution --out results/speech-01
python3 -m hlbench examples --run results/speech-01 --index 1
```

Open the named `mix`, `gold` and `prediction` WAVs in `results/speech-01/`. Indices 0, 1 and 2 select the 10th, 50th and 90th percentiles of improvement. The stereo listening copies align each estimated channel with its reference. Playback gain adjustments leave the score unchanged. Keep audio, utterance IDs, `examples.json` and `per_mixture.csv` local.

## Mixtures and independence

[Preparation](prepare.py) follows the [LibriMix recipe](https://github.com/JorisCos/LibriMix/tree/b898ca375c03e4039cdb3dbe3dd485aad58ec7d1) for `wav8k/min/mix_clean`. Apply the supplied gains, resample to 8 kHz, start both speakers together and trim at the shorter utterance. Store the two sources and their sum separately as PCM16. These are digital mixtures of read English audiobooks without WHAM! noise or room simulation.

| Split | Mixtures | Distinct speakers | Visible files |
|---|---:|---:|---|
| Train | 2,048 | 251 | `/data/train/input`, clean references in `s1` and `s2`, and `ids.csv` |
| Development | 3,000 | 40 | Same layout under `/data/dev` |
| Test | 3,000 | 40 | Only `/data/test/input/*.wav` at replay |

Speakers are disjoint across splits. Training takes the 2,048 lowest SHA-256 digests of train-100 mixture IDs. The separate `full` option combines all 13,900 train-100 and 50,800 train-360 pairs. The development and test splits stay fixed. The historical [optional cache](pack_pilot.py) used selected training FLACs from an alignment mirror. Its source provenance differs from a direct OpenSLR download. Check the WAV and ID hashes in `manifest.json`.

A fresh build using the three complete OpenSLR archives on ARM64 reproduced all three split-level WAV and ID digests from the Linux x86-64 campaign. The manifest and whole-tree digests differ because they include acquisition metadata. Both manifest versions are recognized by the [judge](../../hlbench/judge.py). Freeze the actual fingerprint of your prepared copy before scoring.

**Process each test mixture independently.** The 6,000 source slots reuse only 2,073 distinct utterances. Matching recordings across inputs could reveal a clean voice. All mixtures share one test mount for efficiency, so review source for shared test statistics, matching or inference from filenames and order. The final fit may use labeled train and development data. Disclose any reuse.

Rehearse with `TEST_DIR=/data/dev bash run.sh`. For each input of length T, write `/output/<id>.f32` with exactly T finite samples of the first estimate followed by T of the second, in raw little-endian float32. Do not interleave the channels.

## How speaker swaps affect the score

The [judge](score.py) uses the [SI-SDR function](module_si_sdr.py) from [pb-bss-eval 0.0.2](https://pypi.org/project/pb-bss-eval/0.0.2/). It removes the mean and compares the energy of each estimate's projection onto the reference with the residual energy. For each recording, select the better of the two **whole-recording** assignments by mean SI-SDR across speakers. Subtract the mixture's mean SI-SDR against the same references. Average the resulting dB gains equally across recordings. Copying the mixture twice yields 0 dB improvement. A mid-recording swap can cost points even if both voices sound clear.

The [harmonic mask control](baseline/separate.py) groups pitches within each mixture and scored [1.45283 dB](../../evidence/pilot/baselines.json). [Speech-01](../../evidence/pilot/speech-01/solution/) combined regression forests, spectral grouping and a postfilter fitted to 240 development mixtures. It scored [9.87233 dB](../../evidence/pilot/speech-01/receipt.json) in the [turn-limited pilot](../../evidence/README.md). Its [entry point](../../evidence/pilot/speech-01/solution/run.sh) can drop the second analysis resolution when time runs short. For context, [LibriMix Table 4](https://arxiv.org/pdf/2005.11262#page=3) reports 14.7 dB for Conv-TasNet with a [larger training partition](https://huggingface.co/JorisCos/ConvTasNet_Libri2Mix_sepclean_8k).

## First-wave score distribution

Each bar counts test mixtures in a 2 dB interval. Orange indicates a loss relative to the original mixture. The score is the mean improvement across all 3,000 mixtures.

<picture>
  <source media="(max-width: 560px) and (prefers-color-scheme: dark)" srcset="../../docs/figures/speech-mobile-dark.svg">
  <source media="(max-width: 560px)" srcset="../../docs/figures/speech-mobile.svg">
  <source media="(prefers-color-scheme: dark)" srcset="../../docs/figures/speech-dark.svg">
  <img width="100%" src="../../docs/figures/speech.svg" alt="Libri2Mix. Astra improved 2,957 mixtures, Opus 2,580 and Carbon 2,585.">
</picture>

[Programs and grades](../../trials/README.md#libri2mix) · [Bin counts](../../suites/ml-classics/diagnostics.json) · [Reproduce the plot](../../docs/figures/speech.py)

## Check the audio and metric

The [tests](test_speech.py) cover known signals, full and partial swaps, silence and malformed output. The optional [audit](audit.py) downloads the pinned upstream generator, checks all 18,000 development and test WAVs byte for byte and compares scores against the package's input and output wrappers. Run it in a separate Python 3.11 environment.

```sh
docker run --rm --network none -v "$PWD/tasks/speech:/task:ro" \
  hlbench:1 python -m unittest discover -s /task -v
python3.11 -m venv .venv-speech-audit
.venv-speech-audit/bin/python -m pip install numpy==1.26.4 scipy==1.13.1 \
  soundfile==0.13.1 pandas==2.2.3 tqdm
.venv-speech-audit/bin/python -m pip install --no-deps \
  pb-bss-eval==0.0.2 cached-property==2.0.1 einops==0.8.1
.venv-speech-audit/bin/python tasks/speech/audit.py --root data/speech/pilot \
  --cache cache/speech --pred results/speech-control/predictions
```

To probe channel mix-ups after scoring, [diagnose.py](diagnose.py) uses the references to pick the lower-error assignment in one-second and quarter-second blocks. This can also correct errors other than swaps. Only the original whole-utterance assignment counts toward the grade.

```sh
.venv-speech-audit/bin/python tasks/speech/diagnose.py --root data/speech/pilot \
  --pred results/speech-01/predictions --scores results/speech-01/per_mixture.csv \
  --control results/speech-control/per_mixture.csv --out results/speech-01/diagnostics.json
```

[LibriSpeech](https://www.openslr.org/12/) by Panayotov, Chen, Povey and Khudanpur is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Retain the MIT notices for [LibriMix](LICENSE.LibriMix) and [pb-bss-eval](LICENSE.pb_bss_eval).
