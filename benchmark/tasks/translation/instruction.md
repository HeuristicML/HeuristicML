# German to English translation

Translate each German TED segment into English. The data follows the full fairseq IWSLT14 German-to-English split (160,239 training, 7,283 development and 6,750 test segments). Both languages are already lowercased and tokenized with Moses. Spaces separate tokens. Keep the target convention, including punctuation and escaped characters, as shown in the training references.

Translate each test segment independently. You may use all tokens on that line. Do not use context, vocabulary counts or translations from other test segments. The judge computes BLEU over the whole corpus after prediction.

* Training files are `/data/train/source.de` and `/data/train/reference.en`. The development set has the same two filenames in `/data/dev`. Each line is one segment, aligned by line number.
* Your standalone entry point is `bash run.sh`, with no arguments. Read `source.de` in the directory given by `TEST_DIR` (default `/data/test`). During development you can use `TEST_DIR=/data/dev bash run.sh`. Only the final evaluation has test inputs.
* Write `/output/predictions.en` in UTF-8 with one nonempty English translation per input line in the same order. Use LF line endings. Include no header, IDs or scores.

Maximize corpus BLEU-4 (0–100) on the tokenized text. The scorer lowercases both sides and applies no other tokenization, smoothing or effective-order correction. Pool clipped n-gram matches and totals across segments for each order from 1 to 4. The score is 100 times the geometric mean of these four precisions times the brevity penalty, min(1, exp(1 − reference length / candidate length)), using corpus token counts. A missing order or zero precision gives zero BLEU.

Development bitext may be used for calibration. You may keep scoring weights fitted during this attempt. Do not ask the authoring agent to translate any examples or supply any part of the lexicon.

## Harbor submission

Start from scratch in /work. Write the complete standalone program, including source and fitted files, directly in /submission. Only that directory is collected. Test your entry points from there on development data before finishing. Inspect aggregate diagnostics only. Never print or transmit individual examples or labels. Use supplied data and installed tools only. No neural networks or gradient-based descent, including discarded experiments. Read /rules/methods-guide.md for the method boundaries. Submit at most 200 regular files and 4 GiB, with no links. Each entry runs offline for up to 3,600 seconds in a fresh copy with an empty /output.
