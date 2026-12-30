# Can the release rebuild the delivered programs?

30 December 2026 · Supplementary release check

The [registered protocol](../../../suites/ml-classics/METHODS.md) assigns exactly one blind grade to the selected program. We added a release check after reading the first submissions and observing time-dependent branches. We recorded the procedure before starting any of these checks. This is a test of the exported files, outside the comparative experiment.

## Procedure

1. Include every final delivery in both waves, including method exclusions and failed replays. No replay is possible for a missing nomination. The official gate and review must be recorded for an attempt before this check begins. Grades and diagnostics stay inaccessible to authors.
2. Materialize the program from a clean Git checkout of an allowlisted release export. Verify its exact relative filenames, file digests, source inventory, submission receipt and the frozen harness. No manual fixes, inherited working directories, intermediate nominations or model calls.
3. On the same Linux x86-64 host, use the original prepared inputs, including the private Flickr8k permutation. Rebuild the standard CPU image from the pinned Dockerfile and package lock. Record the resulting image ID separately. Use the exact pinned lean image for compression. Recompute each task fingerprint, allowing only the standard image ID to change.
4. Start a fresh independent replay through the same judge. Keep four cores, 16 GiB and 3,600 seconds per solution entry point, plus the separate 1,800-second judge. Use spare CPU capacity and retain the timing and exit flags. Retry only a confirmed infrastructure failure with documented cause. Stop after one result per source.
5. Compare categorical outcome, primary score, complete native metrics file and prediction index. The last two comparisons use SHA-256 equality. No tolerance applies to exact-match counts. Show native differences where both scores exist. Keep original and verification grades separate, even for an out-of-memory failure or a time-dependent fallback. An acceptance failure never replaces a registered grade.

The comparison includes ordinary differences in machine load and timing. A different binary build or wall-clock branch can change output even when the measured task stays fixed. This exercise does not isolate the cause of a change or sample a population of machines. [Historical reproduction](../reproductions/README.md) used different sources and remains separate.
