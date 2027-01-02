# Separate two speakers from one microphone

Recover both clean speech waveforms from each Libri2Mix `wav8k/min/mix_clean` mixture. The sources start together and end at the shorter utterance. Each input is one mono 8 kHz PCM16 WAV. There are 3,000 test mixtures. Separate **each mixture independently**. You may estimate both voices together using the entire waveform and permitted training and development resources. Do not match repeated speech across mixtures or use other test recordings, filenames or file order as evidence about the speakers.

* `/data/train/input/*.wav` contains mixtures. The corresponding clean sources are in `/data/train/s1` and `/data/train/s2` with the same filename. `/data/train/ids.csv` maps filenames to the two original LibriSpeech utterance IDs. The first field of each utterance ID before the hyphen identifies its speaker. Pilot training includes 2,048 mixtures. Full training includes 64,700.
* `/data/dev` has the same layout, with 3,000 labeled mixtures. Training, development and test speakers are disjoint.
* Submit `run.sh` with no arguments. Read all `*.wav` in `$TEST_DIR/input`, defaulting `TEST_DIR` to `/data/test`. Test contains only mixtures and is available only during final evaluation. Try `TEST_DIR=/data/dev bash run.sh` for development.
* For every `input/<id>.wav` of length T samples write exactly one `/output/<id>.f32` containing two finite waveforms of length T. Use raw little-endian float32, **first all T samples of one speaker, then all T samples of the other**. For example, `np.stack([a, b]).astype('<f4').tofile(path)`. No headers or other files.

Maximize mean scale-invariant signal-to-distortion ratio improvement (SI-SDRi), in dB. For each mixture choose the better of the two whole-utterance assignments by average SI-SDR over both sources. Subtract the average SI-SDR of the original mixture against the same two references, then average equally across mixtures.

The judge reads PCM16 WAV samples as floating point values scaled by 1/32768 and computes in float64. Let s and y be the reference and estimate with their respective means removed, and ε = 1e-8. The projection is p = s ⟨s,y⟩ / (‖s‖² + ε). The pair score is SI-SDR = 10 log₁₀(‖p‖² / (‖y − p‖² + ε) + ε).

Each test recording must be processed independently. No matching, speaker inference or statistics across test recordings. You may use the labeled train and dev splits for fitting.

## Harbor submission

Start from scratch in /work. Write the complete standalone program, including source and fitted files, directly in /submission. Only that directory is collected. Test your entry points from there on development data before finishing. Inspect aggregate diagnostics only. Never print or transmit individual examples or labels. Use supplied data and installed tools only. No neural networks or gradient-based descent, including discarded experiments. Read /rules/methods-guide.md for the method boundaries. Submit at most 200 regular files and 4 GiB, with no links. Each entry runs offline for up to 3,600 seconds in a fresh copy with an empty /output.
