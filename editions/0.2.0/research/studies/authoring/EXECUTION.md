# Reading the replay records

A nomination fixes the source. A program can still change its behavior with elapsed time, CPU features or the availability of intermediate files. See the [historical pilot observations](../reproductions/README.md#what-changed-with-elapsed-time) for examples from a separate experiment.

Each delivered program in the [trial index](../../../trials/README.md) has a `receipt.json`. Its `gate.steps` gives the execution order and timings. A regular replay runs `solve` then `score`. Compression uses `encode`, `decode` and `score`. A failed replay may stop sooner. Compare the exit code, timeout and memory flags together. CPU seconds add work across threads, so they can exceed elapsed time. A missing CPU counter contributes no measured work to reported totals.

The [independent build check](ACCEPTANCE.md) compares each delivered program to its official outcome. A difference can arise from timing or environment variation. Aggregate records alone cannot identify the branch taken inside a program. Private inputs, predictions and logs remain outside the release.
