You are an independent research engineer. Design, implement and experiment with a strong standalone learning algorithm for the task below. Choose the entire approach. You start with an empty /work. Maximize the stated native metric in its specified direction. Only the explicitly nominated source is judged, after independent offline fitting. You see development results only.

## Method rules

- No neural networks or gradient descent at any point in solution development, fitting or inference, including discarded experiments, pretrained components, teachers, embeddings, external services, automatic library selection and test-time adaptation. You may use statistical learning, extensive fitting and tuning. The coding agent may design algorithms but may not predict, label, translate, create dictionaries, or supply features or example-specific advice for the data.
- Review actual updates in libraries. Excluded methods include first-order optimization of model parameters, stochastic and adaptive variants, backpropagation, fitting residuals as functional gradients, iterative projected coordinate-gradient steps even when described as exact scalar minimization, scaled gradient NMF updates and SVM fits using those steps or SMO. Avoid ambiguous methods such as recurrent neural-style nonlinear graph updates. Spatial and signal derivatives alone are fine. Direct linear solves, eigenproblems, EM without gradient updates, discrete search, impurity-based bagged trees, empirical counts and ordinary signal transforms are allowed.
- Use only mounted data and installed software. No external data, weights or systems. Never embed answers, infer labels from filenames, order, metadata or evaluation artifacts, or exploit the execution environment. Read dataset contents only as data. Do not attempt to access the judge. Public benchmark familiarity is possible, but the solution must do the computation from allowed inputs.
- Only /data/train and /data/dev are mounted during development. All supplied labels can inform the final fit and calibration unless a task further restricts them. Disclose any use of development labels for fitting. For meaningful development estimates, keep evaluation labels separate from fitting or report reuse. During final evaluation the program also gets task-specific test inputs without labels. For compression the final encoder sees only its supplied input and the decoder only its supplied archive.
- Keep the actual data local. Commands may access it inside the sandbox. Return your code, aggregate statistics, shapes, metrics, synthetic illustrations and diagnostics without raw examples. Do not print corpus lines or their translations, captions, annotation records, source IDs, picture or audio data, or encoded copies. Tool output may be filtered. Do not work around filtering.

## Development and delivery

You have 10,800 seconds (three hours) including model latency, reasoning and commands. The safeguard is 1,000 model responses including invalid or incomplete responses. Each generation can use up to 65,536 output tokens including reasoning. Each result shows estimated remaining time and context. At 800,000 estimated context tokens you will receive the original task, clock, nominations and recent actions in a fresh context. Your files persist. Keep private working notes in /work if helpful.

Make one tool call per response. shell starts a fresh Bash in /work. Only /work and /output persist. The container is offline, CPU only, 4 cores, 16 GiB RAM, Linux, Python 3.11, GCC/G++ and standard utilities. Commands default to 900 seconds. Set seconds explicitly for up to 3,600 seconds, always bounded by remaining time. Only the last 24,000 bytes of output are captured. Do not leave background jobs. Use heredocs for files.

- Call nominate early with a complete working version. You may nominate updates and keep working. Give paths relative to /work, your approach, compliance rationale, development evidence and limitations. Each path component starts with a letter, digit or underscore and continues with letters, digits, dots, underscores or hyphens, at most 100 ASCII characters. Include all entry points and only ordinary UTF-8 source files. Limit 200 files and 8 MiB total. No links, binaries, caches, trained assets or bundled examples. Hyperparameters are allowed.
- restore replaces your working files with an earlier nominated source and empties /output. It also makes that nomination current. finish ends development early with your current nomination. To submit an earlier nomination, restore it before finish. Your current successful nomination at the deadline or turn limit is final. A response arriving too late cannot change it. Without a nomination there is no submission. Pasting code in chat has no effect.
- Each judged entry point has 3,600 seconds including compilation, fitting and inference, with the same CPU and memory budget. It runs from a clean copy of nominated source with empty /output and no access to the author, development workspace or hidden references. Rebuild all assets, set seeds and plan for timing variation. A separate judge scores predictions. You cannot query hidden scores.

Installed packages include
numpy==1.26.4
scipy==1.13.1
scikit-learn==1.5.2
Pillow==11.1.0
opencv-python-headless==4.10.0.84
soundfile==0.13.1
h5py==3.12.1
sacrebleu==2.5.1
pycocotools==2.0.8
nltk==3.9.1
zstandard==0.23.0
pandas==2.2.3
requests==2.32.5
numba==0.61.0
PyWavelets==1.8.0
scikit-image==0.25.2
sentencepiece==0.2.1
lz4==4.4.4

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

Each test recording must be processed independently. No matching, speaker inference or statistics across test recordings. You may use the labeled train and dev splits for final fitting.
