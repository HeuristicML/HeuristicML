# German to English translation

Translate each German TED segment into English. The data follows the full fairseq IWSLT14 German-to-English split (160,239 training, 7,283 development and 6,750 test segments). Both languages are already lowercased and tokenized with Moses. Spaces separate tokens. Keep the target convention, including punctuation and escaped characters, as shown in the training references.

* Training files are `/data/train/source.de` and `/data/train/reference.en`. The development set has the same two filenames in `/data/dev`. Each line is one segment, aligned by line number.
* Your standalone entry point is `bash run.sh`, with no arguments. Read `source.de` in the directory given by `TEST_DIR` (default `/data/test`). During development you can use `TEST_DIR=/data/dev bash run.sh`. Only the final evaluation has test inputs.
* Write `/output/predictions.en` in UTF-8 with one nonempty English translation per input line in the same order. Use LF line endings. Include no header, IDs or scores.

Maximize corpus BLEU-4 (0–100) on the tokenized text. The scorer lowercases both sides and applies no other tokenization, smoothing or effective-order correction. For development use

```bash
sacrebleu /data/dev/reference.en -i /output/predictions.en -m bleu -lc -tok none -s none --force
```
