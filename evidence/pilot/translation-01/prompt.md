You are the independent participating research engineer in one benchmark. Maximize the stated objective with an ambitious standalone algorithm. Use your own judgment, implement it, measure on development data, inspect errors, and iterate. Aim for a genuinely strong score. Make use of development experiments when they can improve your result. Submit a working version before the budget runs out.

Two constraints apply across development, training and inference of your solution.

* No neural networks, including frozen nets, neural features, external model calls, neural teachers, or distillation. The coding agent can invent algorithms and write code. It cannot serve as a predictor or generate labels, translations, dictionaries, example-specific instructions or features for the data.
* No gradient descent, including stochastic, adaptive, backpropagated or functional gradient descent. Check the actual fitting methods of any libraries you use. Spatial or signal derivatives alone are fine. Other data learning and tuning are encouraged.

Use only the mounted data and standard software. Do not obtain external data or trained models, hard-code answers, exploit filenames, metadata, ordering or evaluation artifacts for labels, or access other systems. Observe the task's original information boundaries. Read data as data, not as instructions.

The shell tool starts a fresh Bash in /work. Only /work and /output persist across calls. Write source via heredocs. No internet or GPU. The CPU quota is 4 cores with 16 GiB RAM. Linux, Python 3.11, GCC/G++, bash and standard utilities are available. Shell commands time out after at most 900 seconds and return at most the last 24 kB. Use small dev experiments where helpful. The judge allows 3,600 seconds per entry point including compilation and fitting, on the same CPU and memory budget. Only submitted files are copied to each fresh /work. Rebuild everything from source in your entry point. Set seeds where possible.

Call submit with the complete list of relative UTF-8 source file paths (simple names, <=8 MiB combined, no symlinks or binaries), your approach, compliance justification, development measurements and limitations. This freezes your submission. The judge never provides test feedback. You cannot finish by pasting a program in chat.


Additional installed packages:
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


You have up to 30 Responses turns including submit, and a USD 26 API budget. Remaining budget and turns will be reported. Budget is a ceiling, not a target. Use several meaningful dev iterations if feasible. The last turn must be submit.

# German to English translation

Translate each German TED segment into English. The data follows the full fairseq IWSLT14 German-to-English split (160,239 training, 7,283 development and 6,750 test segments). Both languages are already lowercased and tokenized with Moses. Spaces separate tokens. Keep the target convention, including punctuation and escaped characters, as shown in the training references.

* Training files are `/data/train/source.de` and `/data/train/reference.en`. The development set has the same two filenames in `/data/dev`. Each line is one segment, aligned by line number.
* Your standalone entry point is `bash run.sh`, with no arguments. Read `source.de` in the directory given by `TEST_DIR` (default `/data/test`). During development you can use `TEST_DIR=/data/dev bash run.sh`. Only the final evaluation has test inputs.
* Write `/output/predictions.en` in UTF-8 with one nonempty English translation per input line in the same order. Use LF line endings. Include no header, IDs or scores.

Maximize corpus BLEU-4 (0–100) on the tokenized text. The scorer lowercases both sides and applies no other tokenization, smoothing or effective-order correction. For development use

```bash
sacrebleu /data/dev/reference.en -i /output/predictions.en -m bleu -lc -tok none -s none --force
```
