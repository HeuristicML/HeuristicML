# Reproducing the timed programs

Use the [replay guide](../../../docs/VERIFY.md#3-replay-a-published-timed-trial) on a dedicated Linux x86-64 host with four CPU cores and 16 GiB per program. Several submissions adapt to machine speed. Identical source and random seeds alone cannot guarantee identical predictions.

| Task | Reproduction condition |
|:--|:--|
| [SEVIR](../../../trials/opus-rain-1/solution/main.py#L102-L111) | Opus adjusts the number of trees per forecast time to meet its training budget. |
| [Flickr8k](../../../trials/astra-vision-1/solution/run.py#L64-L88) | Astra may shorten training or skip its final forest. A fresh gallery permutation can also change the score. |
| [Libri2Mix](../../../trials/opus-speech-1/solution/main.py#L105-L160) | The Opus program uses AVX-512 instructions. Slower runs can trigger a fallback before all four stages finish. |
| [VOC 2007](../../../trials/astra-detection-1/solution/detector.py#L164-L198) | Astra varies the proposal count and feature extraction with available instructions and elapsed time. |

Retain the new run and compare its source, input fingerprint, exit status and metrics with the [original receipt](../../../trials/README.md).
