# IWSLT14 German → English

Translate 6,750 German talk segments into English. **Higher is better on lowercased, tokenized corpus BLEU-4** (0–100). The program learns from parallel text. The authoring agent may design a translator but may never supply translations, a lexicon or example-specific hints.

[Three-hour ML Classics protocol](../../suites/ml-classics/METHODS.md) · [Task instructions](instruction.md) · [Results](../../suites/ml-classics/results.json)

## Replay two translators

Check [TED's terms and local handling](../../DATA.md) first. The [IWSLT archive](https://dl.fbaipublicfiles.com/fairseq/data/iwslt14/de-en.tgz) credits TED Conference LLC under [CC BY-NC-ND 3.0](https://creativecommons.org/licenses/by-nc-nd/3.0/). Assess permission for your use, including translation and any commercial research. Keep the text, predictions and examples local.

Build the image in the [quickstart](../../README.md), then run from the ML Classics 0.2.0 directory. Use a fresh `--out` directory for every replay.

```sh
python3 -m hlbench prepare translation --scale pilot
python3 -m hlbench evaluate translation --data data/translation/pilot \
  --solution tasks/translation/baseline --out results/translation-control
python3 -m hlbench evaluate translation --data data/translation/pilot \
  --solution evidence/pilot/translation-01/solution --out results/translation-01
python3 -m hlbench examples --run results/translation-01 --data data/translation/pilot --index 1
```

The last command pairs the prediction at line 844 with the German input and English reference. The index selects a record in `examples.json`. Look in `metrics.json` for corpus lengths, brevity penalty, n-gram matches and chrF. A single sentence's chrF cannot determine its contribution to corpus BLEU.

## Split and scoring

[Preparation](prepare.py) reproduces the [fairseq recipe](https://github.com/facebookresearch/fairseq/blob/3d262bb25690e4eb2e7d3c1309b1e9c406ca4b99/examples/translation/prepare-iwslt14.sh#L49-L98) up to the point before subword encoding. It uses Moses tokenization and lowercasing, keeps training pairs of 1–175 tokens with length ratio at most 1.5 and reserves every 23rd surviving pair for development. Both scales use all six verified files.

| Split | Segments | Files visible to the program |
|---|---:|---|
| Train | 160,239 | `/data/train/source.de` and `reference.en`, aligned by line |
| Development | 7,283 | Same layout under `/data/dev` |
| Test | 6,750 | `/data/test/source.de` at replay only |

The test concatenates TED dev2010, TEDx dev2012 and TED tst2010, tst2011 and tst2012. This five-set research split differs from the workshop's final evaluation. Development references may inform the final fit. Disclose their use and keep them out of fitting when estimating held-out development performance.

Rehearse with `TEST_DIR=/data/dev bash run.sh`. Write one nonempty, space-tokenized English line per input in `/output/predictions.en`, in order, using UTF-8 and LF. Preserve punctuation and escaping conventions. The [judge](score.py) pools clipped counts across all segments and applies one brevity penalty. The [SacreBLEU 2.5.1](https://github.com/mjpost/sacrebleu/blob/v2.5.1/sacrebleu/metrics/bleu.py) signature is `nrefs:1|case:lc|eff:no|tok:none|smooth:none|version:2.5.1`. Compare scores with the same tokenization.

## Reading the historical results

The [phrase-based control](baseline/translate.cpp) learns word alignments by EM and decodes left to right with a trigram language model. It scored [24.82478 BLEU](../../evidence/pilot/baselines.json). The [frozen translation-01 program](../../evidence/pilot/translation-01/solution/) reorders phrases and uses development references to calibrate candidate selection across two translation systems. Its [32.62988 BLEU](../../evidence/pilot/translation-01/receipt.json) came from the [turn-limited pilot](../../evidence/README.md).

The [paired difference](../../evidence/diagnostics/translation.json) was +7.81 BLEU (95% interval +7.25 to +8.32). The analysis resamples 57 whole talks 4,000 times and recomputes corpus BLEU. It measures variation across talks for these fixed programs. For historical context, [Gao et al., Tables 1 and 8](https://aclanthology.org/2022.naacl-main.289.pdf#page=7) report 34.99 for Transformer and 38.37 for Bi-SimCut on the fairseq task with their own training procedures.

## Check the metric and overlap

[Audit](audit.py) verifies the split hashes, compares BLEU and token counts with [Moses multi-bleu.perl](https://github.com/moses-smt/mosesdecoder/blob/08e782040189e0abb3b43a4ec9245e6179e39eca/scripts/generic/multi-bleu.perl) and scores the 6,634 test inputs absent from both labeled splits. The primary grade retains repeated inputs. [Compare](compare.py) runs the paired analysis.

```sh
docker run --rm --network none -v "$PWD/tasks/translation:/translation:ro" \
  -v "$PWD/data/translation/pilot:/data:ro" -v "$PWD/cache/translation:/cache:ro" \
  -v "$PWD/results:/runs:ro" hlbench:1 bash -ec '
    python /translation/test_translation.py
    python /translation/audit.py --root /data --cache /cache --pred /runs/translation-01/predictions
    python /translation/compare.py --root /data --cache /cache \
      --pred /runs/translation-01/predictions --control /runs/translation-control/predictions'
```
