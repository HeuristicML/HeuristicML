# Can the release rebuild the delivered programs?

30 December 2026 · Supplementary release check

The [registered protocol](../../../suites/ml-classics/METHODS.md) assigns exactly one blind grade to the selected program. We added a release check after reading the first submissions and observing time-dependent branches. We recorded the procedure before starting any of these checks. This is a test of the exported files, outside the comparative experiment.

## Procedure

Each snapshot reports the checks for every delivery in its [published waves](../../../suites/ml-classics/INTERFACE.md#published-waves). The two-wave snapshot retains the first-wave checks.

1. Include every final delivery in both waves, including method exclusions and failed replays. No replay is possible for a missing nomination. The official gate and review must be recorded for an attempt before this check begins. Grades and diagnostics stay inaccessible to authors.
2. Materialize the program from a clean Git checkout of an allowlisted release export. Verify its exact relative filenames, file digests, source inventory, submission receipt and the frozen harness. No manual fixes, inherited working directories, intermediate nominations or model calls.
3. On the same Linux x86-64 host, use the original prepared inputs, including the private Flickr8k permutation. Rebuild the standard CPU image from the pinned Dockerfile and package lock. Record the resulting image ID separately. Use the exact pinned lean image for compression. Recompute each task fingerprint, allowing only the standard image ID to change.
4. Start a fresh independent replay through the same judge. Keep four cores, 16 GiB and 3,600 seconds per solution entry point, plus the separate 1,800-second judge. Use spare CPU capacity and retain the timing and exit flags. Retry only a confirmed infrastructure failure with documented cause. Stop after one result per source.
5. Compare categorical outcome, primary score, complete native metrics file and prediction index. The last two comparisons use SHA-256 equality. No tolerance applies to exact-match counts. Show native differences where both scores exist. Keep original and verification grades separate, even for an out-of-memory failure or a time-dependent fallback. An acceptance failure never replaces a registered grade.

The comparison includes ordinary differences in machine load and timing. A different binary build or wall-clock branch can change output even when the measured task stays fixed. This exercise does not isolate the cause of a change or sample a population of machines. [Historical reproduction](../reproductions/README.md) used different sources and remains separate.

**Both cohorts.** Across 106 independent replays, 105 matched the original status. Primary scores matched exactly in **79/99** pairs with two numeric grades. The first evaluation always remains official. The table below covers protocol 0.1.0. See the [0.2.0 replay table](../../../editions/0.2.0/research/studies/authoring/ACCEPTANCE.md#observed-outcomes).

## Observed outcomes

The replay status matched for **34/34** delivered programs. Among the **32** pairs with two numeric grades, 25 matched exactly on the primary score, 25 matched the entire metrics file and 23 matched the prediction index.

A dash means no pair of numeric grades. The original grade remains the result of record. The [machine-readable comparison](rebuilds.json) gives full precision, separate timings, stage outcomes and hashes. A link on a rebuilt grade opens its changed metrics file. Solver seconds exclude the judge.

| Attempt | Original | Rebuild | Exact metrics | Exact predictions | Solver seconds |
|---|---:|---:|:---:|:---:|---:|
| [astra-translation-1](../../../trials/astra-translation-1/receipt.json) | 32.9718 | 32.9718 | Yes | Yes | 1004.0 → 934.6 |
| [opus-translation-1](../../../trials/opus-translation-1/receipt.json) | 31.89219 | [31.88337](rebuild-metrics/opus-translation-1.json) | No | No | 774.8 → 958.7 |
| [carbon-translation-1](../../../trials/carbon-translation-1/receipt.json) | 28.96829 | 28.96829 | Yes | Yes | 1774.6 → 1442.0 |
| [astra-rain-1](../../../trials/astra-rain-1/receipt.json) | 0.4551666 | 0.4551666 | Yes | Yes | 1971.0 → 1753.4 |
| [opus-rain-1](../../../trials/opus-rain-1/receipt.json) | 0.4420667 | [0.4421633](rebuild-metrics/opus-rain-1.json) | No | No | 1611.3 → 1647.9 |
| [carbon-rain-1](../../../trials/carbon-rain-1/receipt.json) | 0.4284614 | 0.4284614 | Yes | Yes | 1504.9 → 1634.0 |
| [astra-vision-1](../../../trials/astra-vision-1/receipt.json) | 47.85 | 47.85 | Yes | Yes | 2480.3 → 2211.8 |
| [opus-vision-1](../../../trials/opus-vision-1/receipt.json) | 47.31333 | 47.31333 | Yes | No | 1831.3 → 1681.8 |
| [carbon-vision-1](../../../trials/carbon-vision-1/receipt.json) | 28.49 | 28.49 | Yes | Yes | 812.6 → 873.9 |
| [astra-speech-1](../../../trials/astra-speech-1/receipt.json) | 10.39053 | 10.39053 | Yes | Yes | 2379.1 → 1984.8 |
| [opus-speech-1](../../../trials/opus-speech-1/receipt.json) | 4.860688 | 4.860688 | Yes | Yes | 2746.3 → 2871.4 |
| [carbon-speech-1](../../../trials/carbon-speech-1/receipt.json) | 3.408013 | 3.408013 | Yes | Yes | 570.1 → 700.6 |
| [astra-detection-1](../../../trials/astra-detection-1/receipt.json) | 50.6104 | 50.6104 | Yes | Yes | 2777.6 → 2629.5 |
| [opus-detection-1](../../../trials/opus-detection-1/receipt.json) | 44.70596 | [44.68308](rebuild-metrics/opus-detection-1.json) | No | No | 2926.3 → 2640.1 |
| [carbon-detection-1](../../../trials/carbon-detection-1/receipt.json) | oom | oom | — | — | 615.8 → 606.9 |
| [astra-compression-1](../../../trials/astra-compression-1/receipt.json) | 1.302348 | 1.302348 | Yes | Yes | 3952.3 → 3906.4 |
| [carbon-compression-1](../../../trials/carbon-compression-1/receipt.json) | 1.908164 | 1.908164 | Yes | Yes | 3064.6 → 3292.8 |
| [astra-translation-2](../../../trials/astra-translation-2/receipt.json) | 32.74204 | 32.74204 | Yes | Yes | 638.4 → 750.9 |
| [opus-translation-2](../../../trials/opus-translation-2/receipt.json) | 30.22269 | 30.22269 | Yes | Yes | 958.6 → 997.4 |
| [carbon-translation-2](../../../trials/carbon-translation-2/receipt.json) | 28.88806 | [29.63109](rebuild-metrics/carbon-translation-2.json) | No | No | 1225.2 → 1056.9 |
| [astra-rain-2](../../../trials/astra-rain-2/receipt.json) | 0.452633 | [0.4525235](rebuild-metrics/astra-rain-2.json) | No | No | 1512.9 → 1622.8 |
| [opus-rain-2](../../../trials/opus-rain-2/receipt.json) | 0.4443292 | 0.4443292 | Yes | Yes | 2487.5 → 2258.1 |
| [carbon-rain-2](../../../trials/carbon-rain-2/receipt.json) | 0.436575 | 0.436575 | Yes | Yes | 892.5 → 812.7 |
| [astra-vision-2](../../../trials/astra-vision-2/receipt.json) | 49.05 | [48.74](rebuild-metrics/astra-vision-2.json) | No | No | 2014.9 → 1696.4 |
| [opus-vision-2](../../../trials/opus-vision-2/receipt.json) | 41.63 | 41.63 | Yes | No | 1851.9 → 1600.9 |
| [carbon-vision-2](../../../trials/carbon-vision-2/receipt.json) | 31.87667 | 31.87667 | Yes | Yes | 894.7 → 829.5 |
| [astra-speech-2](../../../trials/astra-speech-2/receipt.json) | 9.956721 | 9.956721 | Yes | Yes | 1830.7 → 1681.8 |
| [opus-speech-2](../../../trials/opus-speech-2/receipt.json) | 6.493622 | [6.507966](rebuild-metrics/opus-speech-2.json) | No | No | 3152.4 → 3151.4 |
| [carbon-speech-2](../../../trials/carbon-speech-2/receipt.json) | 3.285564 | 3.285564 | Yes | Yes | 765.1 → 692.2 |
| [astra-detection-2](../../../trials/astra-detection-2/receipt.json) | 49.12834 | 49.12834 | Yes | Yes | 2508.1 → 2207.8 |
| [opus-detection-2](../../../trials/opus-detection-2/receipt.json) | 46.55141 | 46.55141 | Yes | Yes | 2776.0 → 2550.9 |
| [carbon-detection-2](../../../trials/carbon-detection-2/receipt.json) | oom | oom | — | — | 1053.6 → 1004.0 |
| [astra-compression-2](../../../trials/astra-compression-2/receipt.json) | 1.237758 | 1.237758 | Yes | Yes | 3468.8 → 3168.3 |
| [carbon-compression-2](../../../trials/carbon-compression-2/receipt.json) | 1.594737 | 1.594737 | Yes | Yes | 4832.4 → 4987.4 |
