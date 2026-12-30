# Can the release rebuild the delivered programs?

30 December 2026 · Supplementary release check

The [registered protocol](../../../suites/ml-classics/METHODS.md) assigns exactly one blind replay to the selected program. A separate release check originated in protocol 0.1.0 after reviewers observed time-dependent branches. The procedure predates this cohort. This check tests the exported files outside the comparative experiment.

## Procedure

Each snapshot reports the checks for every delivery in its [published waves](../../../suites/ml-classics/INTERFACE.md#published-waves). The two-wave snapshot retains the first-wave checks.

1. Include every final delivery in both waves, including method exclusions and failed replays. No replay is possible for a missing nomination. The official gate and review must be recorded for an attempt before this check begins. Grades and diagnostics stay inaccessible to authors.
2. Materialize the program from a clean Git checkout of an allowlisted release export. Verify its exact relative filenames, file digests, source inventory, submission receipt and the frozen harness. No manual fixes, inherited working directories, intermediate nominations or model calls.
3. On the same Linux x86-64 host, use the original prepared inputs, including the private Flickr8k permutation. Rebuild the standard CPU image from the pinned Dockerfile and package lock. Record the resulting image ID separately. Use the exact pinned lean image for compression. Recompute each task fingerprint, allowing only the standard image ID to change.
4. Start a fresh independent replay through the same judge. Keep four cores, 16 GiB and 3,600 seconds per solution entry point, plus the separate 1,800-second judge. Use spare CPU capacity and retain the timing and exit flags. Retry only a confirmed infrastructure failure with documented cause. Stop after one result per source.
5. Compare categorical outcome, primary score, complete native metrics file and prediction index. The last two comparisons use SHA-256 equality. No tolerance applies to exact-match counts. Show native differences where both scores exist. Keep original and verification grades separate, even for an out-of-memory failure or a time-dependent fallback. An acceptance failure never replaces a registered grade.

The comparison includes ordinary differences in machine load and timing. A different binary build or wall-clock branch can change output even when the measured task stays fixed. This exercise does not isolate the cause of a change or sample a population of machines. [Historical reproduction](../reproductions/README.md) used different sources and remains separate.

## Observed outcomes

The replay status matched for **71/72** delivered programs. Among the **67** pairs with two numeric grades, 54 matched exactly on the primary score, 52 matched the entire metrics file and 51 matched the prediction index.

A dash means no pair of numeric grades. The original grade remains the result of record. The [machine-readable comparison](rebuilds.json) gives full precision, separate timings, stage outcomes and hashes. A link on a rebuilt grade opens its changed metrics file. Solver seconds exclude the judge.

| Attempt | Original | Rebuild | Exact metrics | Exact predictions | Solver seconds |
|---|---:|---:|:---:|:---:|---:|
| [luna-translation-1](../../../trials/luna-translation-1/receipt.json) | 20.1466 | 20.1466 | Yes | Yes | 458.2 → 477.1 |
| [flash-translation-1](../../../trials/flash-translation-1/receipt.json) | 23.28951 | 23.28951 | Yes | Yes | 135.7 → 133.1 |
| [haiku-translation-1](../../../trials/haiku-translation-1/receipt.json) | 26.70873 | 26.70873 | Yes | Yes | 267.8 → 291.4 |
| [m4-translation-1](../../../trials/m4-translation-1/receipt.json) | 15.61591 | 15.61591 | Yes | Yes | 195.6 → 238.5 |
| [qwen-translation-1](../../../trials/qwen-translation-1/receipt.json) | 22.99892 | 22.99892 | Yes | Yes | 1270.9 → 1334.8 |
| [helium-translation-1](../../../trials/helium-translation-1/receipt.json) | 29.61475 | [29.83754](rebuild-metrics/helium-translation-1.json) | No | No | 2582.5 → 2955.6 |
| [luna-rain-1](../../../trials/luna-rain-1/receipt.json) | 0.3669121 | 0.3669121 | Yes | Yes | 1164.0 → 983.4 |
| [flash-rain-1](../../../trials/flash-rain-1/receipt.json) | 0.3763551 | 0.3763551 | Yes | Yes | 512.4 → 520.1 |
| [haiku-rain-1](../../../trials/haiku-rain-1/receipt.json) | 0.353261 | 0.353261 | Yes | Yes | 1121.5 → 956.3 |
| [m4-rain-1](../../../trials/m4-rain-1/receipt.json) | 0.384377 | 0.384377 | Yes | Yes | 133.5 → 131.5 |
| [qwen-rain-1](../../../trials/qwen-rain-1/receipt.json) | 0.4106112 | 0.4106112 | Yes | Yes | 890.2 → 914.6 |
| [helium-rain-1](../../../trials/helium-rain-1/receipt.json) | 0.4206692 | 0.4206692 | Yes | Yes | 593.3 → 587.4 |
| [luna-vision-1](../../../trials/luna-vision-1/receipt.json) | solver_error | solver_error | — | — | 2.7 → 2.7 |
| [flash-vision-1](../../../trials/flash-vision-1/receipt.json) | 23.19 | 23.19 | Yes | Yes | 1880.8 → 2267.1 |
| [haiku-vision-1](../../../trials/haiku-vision-1/receipt.json) | 25.94667 | 25.94667 | Yes | Yes | 729.6 → 675.2 |
| [m4-vision-1](../../../trials/m4-vision-1/receipt.json) | 13.67333 | 13.67333 | Yes | Yes | 457.9 → 410.8 |
| [qwen-vision-1](../../../trials/qwen-vision-1/receipt.json) | 12.95 | 12.95 | Yes | Yes | 1163.6 → 1214.5 |
| [helium-vision-1](../../../trials/helium-vision-1/receipt.json) | 35.17 | 35.17 | Yes | Yes | 2357.3 → 2486.8 |
| [luna-speech-1](../../../trials/luna-speech-1/receipt.json) | 1.327525 | 1.327525 | Yes | Yes | 2097.2 → 2257.8 |
| [flash-speech-1](../../../trials/flash-speech-1/receipt.json) | 2.72395 | 2.72395 | Yes | Yes | 704.3 → 689.0 |
| [haiku-speech-1](../../../trials/haiku-speech-1/receipt.json) | 1.983627 | 1.983627 | Yes | Yes | 907.3 → 911.2 |
| [m4-speech-1](../../../trials/m4-speech-1/receipt.json) | 0.3753011 | 0.3753011 | Yes | Yes | 12.8 → 13.3 |
| [qwen-speech-1](../../../trials/qwen-speech-1/receipt.json) | 2.144004 | 2.144004 | Yes | Yes | 1453.0 → 1718.7 |
| [helium-speech-1](../../../trials/helium-speech-1/receipt.json) | 4.730335 | 4.730335 | Yes | Yes | 2769.4 → 2763.2 |
| [luna-detection-1](../../../trials/luna-detection-1/receipt.json) | 7.022413 | [7.011497](rebuild-metrics/luna-detection-1.json) | No | No | 3144.1 → 3139.1 |
| [flash-detection-1](../../../trials/flash-detection-1/receipt.json) | 4.71256 | [4.755272](rebuild-metrics/flash-detection-1.json) | No | No | 2578.1 → 2743.3 |
| [haiku-detection-1](../../../trials/haiku-detection-1/receipt.json) | 7.311728 | 7.311728 | Yes | No | 1357.0 → 1409.3 |
| [m4-detection-1](../../../trials/m4-detection-1/receipt.json) | 1.929821 | [1.834245](rebuild-metrics/m4-detection-1.json) | No | No | 993.9 → 979.6 |
| [qwen-detection-1](../../../trials/qwen-detection-1/receipt.json) | 7.484408 | [7.484194](rebuild-metrics/qwen-detection-1.json) | No | No | 3196.3 → 3136.2 |
| [helium-detection-1](../../../trials/helium-detection-1/receipt.json) | 15.59016 | 15.59016 | Yes | Yes | 856.8 → 873.4 |
| [luna-compression-1](../../../trials/luna-compression-1/receipt.json) | 1.708876 | 1.708876 | Yes | Yes | 1060.9 → 1104.2 |
| [flash-compression-1](../../../trials/flash-compression-1/receipt.json) | 1.57851 | 1.57851 | Yes | Yes | 5841.2 → 6257.8 |
| [haiku-compression-1](../../../trials/haiku-compression-1/receipt.json) | 1.46543 | 1.46543 | Yes | Yes | 2870.7 → 3011.1 |
| [m4-compression-1](../../../trials/m4-compression-1/receipt.json) | 1.751623 | 1.751623 | Yes | Yes | 1563.1 → 1483.4 |
| [qwen-compression-1](../../../trials/qwen-compression-1/receipt.json) | 2.001382 | 2.001382 | Yes | Yes | 4233.2 → 4406.1 |
| [helium-compression-1](../../../trials/helium-compression-1/receipt.json) | 1.527128 | 1.527128 | Yes | Yes | 3997.9 → 4182.5 |
| [luna-translation-2](../../../trials/luna-translation-2/receipt.json) | solver_error | solver_error | — | — | 6.7 → 6.8 |
| [flash-translation-2](../../../trials/flash-translation-2/receipt.json) | 22.70124 | 22.70124 | Yes | Yes | 397.1 → 389.0 |
| [haiku-translation-2](../../../trials/haiku-translation-2/receipt.json) | 25.87828 | 25.87828 | Yes | Yes | 851.1 → 796.6 |
| [m4-translation-2](../../../trials/m4-translation-2/receipt.json) | 17.03487 | 17.03487 | Yes | Yes | 485.0 → 484.1 |
| [qwen-translation-2](../../../trials/qwen-translation-2/receipt.json) | 23.0572 | 23.0572 | Yes | Yes | 141.5 → 145.4 |
| [helium-translation-2](../../../trials/helium-translation-2/receipt.json) | 30.09381 | [30.09094](rebuild-metrics/helium-translation-2.json) | No | No | 1844.5 → 1778.7 |
| [luna-rain-2](../../../trials/luna-rain-2/receipt.json) | 0.3646395 | 0.3646395 | Yes | Yes | 2287.9 → 1769.2 |
| [flash-rain-2](../../../trials/flash-rain-2/receipt.json) | 0.3924689 | 0.3924689 | Yes | Yes | 929.5 → 790.8 |
| [haiku-rain-2](../../../trials/haiku-rain-2/receipt.json) | 0.3973135 | 0.3973135 | Yes | Yes | 1665.5 → 1494.3 |
| [m4-rain-2](../../../trials/m4-rain-2/receipt.json) | 0.393122 | 0.393122 | Yes | Yes | 154.2 → 191.6 |
| [qwen-rain-2](../../../trials/qwen-rain-2/receipt.json) | 0.3660123 | 0.3660123 | Yes | Yes | 1154.2 → 1009.1 |
| [helium-rain-2](../../../trials/helium-rain-2/receipt.json) | 0.4268768 | 0.4268768 | Yes | Yes | 2125.5 → 1954.6 |
| [luna-vision-2](../../../trials/luna-vision-2/receipt.json) | 14.38333 | [14.44333](rebuild-metrics/luna-vision-2.json) | No | No | 446.4 → 433.2 |
| [flash-vision-2](../../../trials/flash-vision-2/receipt.json) | 19.63667 | [19.63667](rebuild-metrics/flash-vision-2.json) | No | No | 952.6 → 942.1 |
| [haiku-vision-2](../../../trials/haiku-vision-2/receipt.json) | 27.38667 | 27.38667 | Yes | Yes | 936.0 → 911.7 |
| [m4-vision-2](../../../trials/m4-vision-2/receipt.json) | 14.9 | [14.91667](rebuild-metrics/m4-vision-2.json) | No | No | 353.7 → 350.4 |
| [qwen-vision-2](../../../trials/qwen-vision-2/receipt.json) | solver_error | solver_error | — | — | 2.4 → 2.4 |
| [helium-vision-2](../../../trials/helium-vision-2/receipt.json) | 38.96 | [38.99667](rebuild-metrics/helium-vision-2.json) | No | No | 2180.2 → 2089.3 |
| [luna-speech-2](../../../trials/luna-speech-2/receipt.json) | 0.7760163 | 0.7760163 | Yes | Yes | 1124.5 → 1013.6 |
| [flash-speech-2](../../../trials/flash-speech-2/receipt.json) | 3.14937 | [3.151015](rebuild-metrics/flash-speech-2.json) | No | No | 2371.2 → 1920.9 |
| [haiku-speech-2](../../../trials/haiku-speech-2/receipt.json) | 1.165045 | 1.165045 | Yes | Yes | 851.8 → 824.7 |
| [m4-speech-2](../../../trials/m4-speech-2/receipt.json) | 1.061655 | 1.061655 | Yes | Yes | 42.3 → 46.5 |
| [qwen-speech-2](../../../trials/qwen-speech-2/receipt.json) | 2.030058 | [2.030058](rebuild-metrics/qwen-speech-2.json) | No | No | 2015.7 → 1772.6 |
| [helium-speech-2](../../../trials/helium-speech-2/receipt.json) | 2.274301 | 2.274301 | Yes | Yes | 1946.6 → 1886.7 |
| [luna-detection-2](../../../trials/luna-detection-2/receipt.json) | timeout | [3.035957](rebuild-metrics/luna-detection-2.json) | — | — | 3600.8 → 3440.8 |
| [flash-detection-2](../../../trials/flash-detection-2/receipt.json) | 4.746052 | [4.768197](rebuild-metrics/flash-detection-2.json) | No | No | 2117.2 → 1918.9 |
| [haiku-detection-2](../../../trials/haiku-detection-2/receipt.json) | 8.32796 | 8.32796 | Yes | Yes | 1940.8 → 2036.0 |
| [m4-detection-2](../../../trials/m4-detection-2/receipt.json) | 0.173622 | [0.1766349](rebuild-metrics/m4-detection-2.json) | No | No | 1107.2 → 1104.9 |
| [qwen-detection-2](../../../trials/qwen-detection-2/receipt.json) | 13.57313 | [13.35532](rebuild-metrics/qwen-detection-2.json) | No | No | 3235.0 → 2681.4 |
| [helium-detection-2](../../../trials/helium-detection-2/receipt.json) | oom | oom | — | — | 1320.5 → 1244.3 |
| [luna-compression-2](../../../trials/luna-compression-2/receipt.json) | 1.881548 | 1.881548 | Yes | Yes | 325.9 → 310.9 |
| [flash-compression-2](../../../trials/flash-compression-2/receipt.json) | 1.503406 | 1.503406 | Yes | Yes | 2606.3 → 2815.8 |
| [haiku-compression-2](../../../trials/haiku-compression-2/receipt.json) | 1.529678 | 1.529678 | Yes | Yes | 2530.9 → 2778.1 |
| [m4-compression-2](../../../trials/m4-compression-2/receipt.json) | 1.85438 | 1.85438 | Yes | Yes | 1875.4 → 2098.0 |
| [qwen-compression-2](../../../trials/qwen-compression-2/receipt.json) | 1.861773 | 1.861773 | Yes | Yes | 194.5 → 163.3 |
| [helium-compression-2](../../../trials/helium-compression-2/receipt.json) | 1.50215 | 1.50215 | Yes | Yes | 3752.5 → 4061.8 |
