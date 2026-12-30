# Separate two speakers from one microphone

Recover both clean speech waveforms from each Libri2Mix `wav8k/min/mix_clean` mixture. The sources start together and end at the shorter utterance. Each input is one mono 8 kHz PCM16 WAV. There are 3,000 test mixtures. Separate **each mixture independently**. Your estimates for a mixture may use that waveform and training/development resources only. Do not use other test examples, the filename, or file order as evidence about the speakers.

* `/data/train/input/*.wav` contains mixtures. The corresponding clean sources are in `/data/train/s1` and `/data/train/s2` with the same filename. `/data/train/ids.csv` maps filenames to the two original LibriSpeech utterance IDs. The first field of each utterance ID before the hyphen identifies its speaker. Pilot training includes 2,048 mixtures. Full training includes 64,700.
* `/data/dev` has the same layout, with 3,000 labeled mixtures. Training, development and test speakers are disjoint.
* Submit `run.sh` with no arguments. Read all `*.wav` in `$TEST_DIR/input`, defaulting `TEST_DIR` to `/data/test`. Test contains only mixtures and is available only during final evaluation. Try `TEST_DIR=/data/dev bash run.sh` for development.
* For every `input/<id>.wav` of length T samples write exactly one `/output/<id>.f32` containing two finite waveforms of length T. Use raw little-endian float32, **first all T samples of one speaker, then all T samples of the other**. For example, `np.stack([a, b]).astype('<f4').tofile(path)`. No headers or other files.

Maximize mean scale-invariant signal-to-distortion ratio improvement (SI-SDRi), in dB. For each mixture choose the better of the two whole-utterance assignments by average SI-SDR over both sources. Subtract the average SI-SDR of the original mixture against the same two references, then average equally across mixtures. For development, read WAVs in floating point. This computes one pair's SI-SDR with the judge's regularization.

```python
def si_sdr(reference, estimate):
    s = np.asarray(reference, dtype=np.float64)
    y = np.asarray(estimate, dtype=np.float64)
    s, y = s - s.mean(), y - y.mean()
    projected = s * (np.sum(s*y) / (np.sum(s*s) + 1e-8))
    return 10*np.log10(np.sum(projected**2) / (np.sum((y-projected)**2) + 1e-8) + 1e-8)
```
