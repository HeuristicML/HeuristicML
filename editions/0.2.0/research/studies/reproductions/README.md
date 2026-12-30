# Replaying the six pilot tasks

**All 13 evaluations matched the pilot** on the native grade, the entire aggregate
metrics record and the prediction index. The comparison covers **12 distinct sources**
and 6,816 output file checks, including one extra SEVIR run. The pilot used a turn
budget. We made no new author calls and drew no new training samples.

We rebuilt the pilot datasets offline from cached sources in a staged copy of the
evaluator. Each task ran its baseline and one historically eligible independent
GPT-6.3 Astra submission. VOC07 uses the second submission because the first was
[excluded](../../../evidence/pilot/detection-01/receipt.json). The
[second prompt](../../../evidence/pilot/detection-02/prompt.md) made the restriction on
partial-gradient steps explicit. Each program ran from source in a fresh workspace
with a separate judge. The final radar replay began after the other twelve runs.

## Results

[Receipts](receipts.json) · [Pilot receipts, prompts and costs](../../../evidence/README.md) ·
[Baseline records](../../../evidence/pilot/baselines.json)

| Task and test scope | Program | Pilot | Replay | Matching files | Solver seconds, pilot → replay |
|---|---|---:|---:|---:|---:|
| IWSLT14, 6,750 segments · BLEU ↑ | [translation-base](../../../tasks/translation/baseline/) | 24.8247791 | 24.8247791 | 1/1 | 76.1 → 60.6 |
|  | [translation-01](../../../evidence/pilot/translation-01/solution/) | 32.6298754 | 32.6298754 | 1/1 | 843.3 → 550.9 |
| SEVIR, 256 windows · CSI-M ↑ | [rain-base](../../../tasks/rain/baseline/) | 0.3496050 | 0.3496050 | 256/256 | 53.1 → 48.8 |
|  | [rain-01](../../../evidence/pilot/rain-01/solution/) | 0.4480406 | 0.4480406 | 256/256 | 2,556.1 → 1,652.0 |
|  | [rain-repeat](../../../evidence/pilot/rain-01/solution/) | 0.4480406 | 0.4480406 | 256/256 | 2,556.1 → 1,686.2 |
| Flickr8k, 6,000 queries · mean recall % ↑ | [vision-base](../../../tasks/vision/baseline/) | 11.7533333 | 11.7533333 | 1/1 | 64.9 → 56.7 |
|  | [vision-01](../../../evidence/pilot/vision-01/solution/) | 49.7466667 | 49.7466667 | 1/1 | 2,400.9 → 1,621.3 |
| Libri2Mix, 3,000 mixtures · SI-SDRi dB ↑ | [speech-base](../../../tasks/speech/baseline/) | 1.4528269 | 1.4528269 | 3,000/3,000 | 77.3 → 68.1 |
|  | [speech-01](../../../evidence/pilot/speech-01/solution/) | 9.8723320 | 9.8723320 | 3,000/3,000 | 2,631.0 → 1,729.1 |
| VOC07, 4,952 images · mAP % ↑ | [detection-base](../../../tasks/detection/baseline/) | 8.6871765 | 8.6871765 | 20/20 | 107.7 → 94.9 |
|  | [detection-02](../../../evidence/pilot/detection-02/solution/) | 44.8950435 | 44.8950435 | 20/20 | 2,882.0 → 1,822.1 |
| enwik8, 100 MB · bits/byte ↓ | [compression-base](../../../tasks/compression/baseline/) | 1.9865318 | 1.9865318 | 2/2 | 173.1 → 187.8 |
|  | [compression-01](../../../evidence/pilot/compression-01/solution/) | 1.3439636 | 1.3439636 | 2/2 | 4,467.3 → 2,633.6 |

SEVIR used one window per event and 576 training windows. Baseline normalized MSE
was 0.00716474. Both program runs reproduced 0.00414013.
The separate [12,159-window extension](../../../evidence/diagnostics/rain.json) lies outside this check.

Each solver had four CPU cores, 16 GiB and 3,600 seconds per entry point. Judges had
1,800 seconds. Solver time includes compilation and fitting. Compression uses separate
encode and decode invocations (1,230.3 and 1,403.3 seconds for the new
program replay). The archive and the restored 100,000,000 bytes both matched. The program
used 1.34766488 bits/byte including source. The 13 runs consumed
10.87 solver and 0.025 judge core-hours. The runs overlapped. All solver and
judge stages exited successfully with no recorded timeout or out-of-memory event.

## What changed with elapsed time?

The solver times changed considerably. The recorded execution markers support the
same branches on these runs. The markers come from the programs' own progress output.

* [VOC07](../../../evidence/pilot/detection-02/solution/main.py) chose a proposal limit
  of 184 at 1,981.9 and 1,219.4 seconds. Past 2,050 seconds that limit drops to
  at most 148. Both runs finished the shape model, reached calibration before
  the 2,950-second switch from 184 to 80 trees and ran refinement.
* [Flickr8k](../../../evidence/pilot/vision-01/solution/visual.py) completed seven visual
  views, including three time-dependent ones. The [ranker](../../../evidence/pilot/vision-01/solution/ranking.py)
  used all six CCA configurations and five pair-training folds each time.
* [Libri2Mix](../../../evidence/pilot/speech-01/solution/run.sh) attempts a second
  resolution when the first finishes before 2,050 seconds. Both runs logged two
  complete 3,000-mixture estimation passes and a fitted postfilter.
* [SEVIR](../../../evidence/pilot/rain-01/solution/radar.py) selects ensemble size by
  batch size. At 256 inputs each run used 64 trees without extra time windows.

## Scope and limitations

Data manifest hashes matched for all six tasks, including the private historical
Flickr8k permutation. Solver and judge image digests, source trees, the replay driver
(`box.py` and `evaluate.py`) and each task's `score.py` matched the pilot receipts.
Of the two speech judge files, the [public pilot receipt](../../../evidence/pilot/speech-01/receipt.json)
retains only the digest of `score.py`. The [replay receipts](receipts.json) also pin
[`module_si_sdr.py`](../../../tasks/speech/module_si_sdr.py). The verifier checks the
current helper against that later digest. Its original pilot digest is unavailable here.

Ancillary code changed, including the command dispatcher, agent interface,
diagnostics and the IWSLT14 preparation script relative to its early baseline.
The last radar run also saw 11 additional framework modules on the host.
All ten Python modules recorded for the first twelve runs kept their digests.
Each run used the existing Linux image and freshly prepared data.

The evaluations used Linux x86-64. A [separate early Flickr8k baseline check](../../../tasks/vision/README.md)
reported 11.74% on macOS arm64. Some submissions use native compilation or
[x86 vector instructions](../../../evidence/pilot/compression-01/solution/build.sh).
A slower machine can also cross a timing threshold. One replay per source and two
for the radar submission provide little evidence about variability on other hardware, random
training draws or fresh author attempts. No ranking or speedup follows from these times.

## Check this record

From the ML Classics 0.2.0 directory, Python 3.10+ and the standard library suffice.

```sh
python3 -B evidence/verify.py
python3 -B research/studies/reproductions/verify.py
```

The [pilot container driver](pilot/hlbench/box.py) and [pilot VOC scorer](pilot/tasks/detection/score.py)
are archived here because their counterparts in 0.2.0 changed. The study verifier
compares the archived files to the original digests. A new evaluation using the
0.2.0 driver will report a driver mismatch even when every prediction matches.
Use the earlier edition at the repository root for a strict historical replay.

The first check validates the historical records and recomputes grades from aggregate
statistics. The [second check](verify.py) pins these replay receipts and compares the
sources, conditions, grades and hashes against the pilot. The shared stage settings
apply to every run. Each prediction index maps relative filenames to SHA-256 digests
of the files. Source indexes use the same format. JSON digests use sorted keys,
compact separators and UTF-8. The file counts compare filename and digest together.
These are consistency checks. The public bundle omits predictions, private assignments
and logs, so it cannot independently establish which output bytes a program produced.

To compare your own replay from the original edition, change to the repository root,
read the [translation task guide](../../../tasks/translation/README.md)
for data access and choose an output path that does not yet exist. Skip the build and preparation
if the image and pilot data are available.

```sh
docker build -t hlbench:1 .
python3 -B -m hlbench prepare translation
python3 -B -m hlbench evaluate translation --data data/translation/pilot \
  --solution evidence/pilot/translation-01/solution --out results/translation-replay
python3 -B research/studies/reproductions/verify.py --compare translation-01 results/translation-replay
```

The optional comparison reads your local prediction bytes and checks the receipt.
Any difference in source, manifest, scorer, replay driver, stage settings, metrics
or output index returns a nonzero status. A rebuilt image can have a new digest,
so the command reports image differences separately. Use `rain-base` for optical flow
and `rain-01` for either replay of the radar forest.

Two fresh preparations can legitimately fail the strict historical manifest check.
Flickr8k uses a new private ordering. The [speech recipe](../../../tasks/speech/README.md)
defaults to OpenSLR train-clean-100, while the pilot used a smaller cache of selected
FLACs from an alignment mirror. The [timed judge](../../../hlbench/judge.py) accepts
both speech manifests and checks WAV and ID hashes. Even with identical predictions,
`--compare` returns 1 for a different manifest. Report the provenance and check the
individual match flags before interpreting the grade.
