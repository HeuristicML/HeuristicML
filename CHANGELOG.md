# Release history

## HeuristicML v0.4.0-preview.1

**ML Classics 0.4.0 Research Preview** · [Quickstart](README.md#quickstart) · [Task guide](benchmark/TASKS.md)

Run any of the six tasks directly with a Harbor agent. Submit source code and optional fitted parameters for independent evaluation. See the [protocol](benchmark/suites/ml-classics/METHODS.md) for scoring and resource limits.

The [December results](docs/RESULTS.md) now include the first DeepSeek Flash speech score after method review. All original measurements are preserved. The [previous release](https://github.com/HeuristicML/HeuristicML/tree/306c13bb06342f02768a09af347f1cd9cbcd80b1) retains the earlier README.

## HeuristicML v0.2.0-preview.1

**Early Research Preview** · [Results](README.md#results) · [CSV](results/trials.csv) · [JSON](results/results.json)

This snapshot reports 108 attempts across 9 models and 6 tasks. It retains the [36 starts](trials/README.md) and adds [72 starts](editions/0.2.0/trials/README.md).

All [36 previously reported attempts](https://github.com/HeuristicML/HeuristicML/tree/f61e0a97765cbce3a5a3f20ae0bb11a2b645cea5) retain their grades, failures and costs. The [first 18](https://github.com/HeuristicML/HeuristicML/tree/24ccd0c3a79d170e395f1f32200583aa53554e7d) remain available separately. The table uses one publication label. Cite the protocol of the individual trial alongside the snapshot version.

[Protocol 0.2.0](editions/0.2.0/suites/ml-classics/METHODS.md) filters individual annotations in development feedback, returns aggregate VOC development scores and records CPU time before stopping timed commands when possible. The Flickr8k training and development order stayed fixed. We changed the hidden image and caption orders on the same test gallery and measured the retrieval baseline again. The two rosters support descriptive comparisons only.

[Independent rebuilds for 0.1.0](research/studies/authoring/ACCEPTANCE.md) and [0.2.0](editions/0.2.0/research/studies/authoring/ACCEPTANCE.md) cover every delivery, including excluded programs. Rebuilds never replace the first evaluation or determine eligibility. See [verification instructions](README.md#verify-the-records).

## HeuristicML v0.1.0-preview.3

> **Early Research Preview**
>
> HeuristicML is an ongoing research project. We are sharing it early to invite experimentation and feedback. Tasks, evaluation protocols, and results are preliminary and subject to change.

The snapshot identifier is `v0.1.0-preview.3`. The [ML Classics protocol](https://github.com/HeuristicML/HeuristicML/blob/4bf6db33a03e98d6d7b44c63210fb4d2ce0bb7d3/suites/ml-classics/rules.json) and its frozen trial records use `0.1.0`. Report both identifiers when citing a score.

The [website](https://heuristicml.org/) first reported 18 starts on 30 December 2026. This repository snapshot preserves those records and adds the second independent start for every model and task. The [36 starts](https://github.com/HeuristicML/HeuristicML/blob/4bf6db33a03e98d6d7b44c63210fb4d2ce0bb7d3/trials/README.md) produced 34 programs, 32 numeric grades and 28 qualifying grades.

The [CSV](https://github.com/HeuristicML/HeuristicML/blob/4bf6db33a03e98d6d7b44c63210fb4d2ce0bb7d3/suites/ml-classics/results.csv) includes every attempt. Each model–task pair has a mean only when both grades qualify. The [release checks](https://github.com/HeuristicML/HeuristicML/blob/4bf6db33a03e98d6d7b44c63210fb4d2ce0bb7d3/research/studies/authoring/ACCEPTANCE.md) compare a separate rebuild with each delivery's original gate.

The [independent replay report](https://github.com/HeuristicML/HeuristicML/blob/4bf6db33a03e98d6d7b44c63210fb4d2ce0bb7d3/research/studies/authoring/ACCEPTANCE.md) covers all delivered programs. The original blind grades remain authoritative.

The earlier [pilot](https://github.com/HeuristicML/HeuristicML/blob/4bf6db33a03e98d6d7b44c63210fb4d2ce0bb7d3/evidence/README.md) limited responses or tool calls, used unequal follow-ups and included a revision with inherited source. Never merge those starts with ML Classics. The published historical full-test SEVIR extension uses 12,159 windows. The cross-lab comparison uses 256 events, one window per event. Flickr8k uses a new private assignment in this release. Historical labels and submission identities remain associated with the original protocol.

The optional [Harbor adapter](https://github.com/HeuristicML/HeuristicML/blob/4bf6db33a03e98d6d7b44c63210fb4d2ce0bb7d3/integrations/harbor/README.md) includes a local demo, six task packages generated on demand and a tool for comparing direct and Harbor results. The reported campaign used the original ML Classics controller directly.

See [study methods](https://github.com/HeuristicML/HeuristicML/blob/4bf6db33a03e98d6d7b44c63210fb4d2ce0bb7d3/suites/ml-classics/METHODS.md), [verification](https://github.com/HeuristicML/HeuristicML/blob/4bf6db33a03e98d6d7b44c63210fb4d2ce0bb7d3/docs/VERIFY.md) and [conditions for adding a task or changing a grader](https://github.com/HeuristicML/HeuristicML/blob/4bf6db33a03e98d6d7b44c63210fb4d2ce0bb7d3/CONTRIBUTING.md).

## HeuristicML v0.1.0-preview.2

> **Early Research Preview**
>
> HeuristicML is an ongoing research project. We are sharing it early to invite experimentation and feedback. Tasks, evaluation protocols, and results are preliminary and subject to change.

The snapshot identifier is `v0.1.0-preview.2`. The [ML Classics protocol](https://github.com/HeuristicML/HeuristicML/blob/24ccd0c3a79d170e395f1f32200583aa53554e7d/suites/ml-classics/rules.json) and its frozen trial records use `0.1.0`. Report both identifiers when citing a score.

The [website](https://heuristicml.org/) and [first preview](https://github.com/HeuristicML/HeuristicML/tree/2dd5d3d4224fac2438aa50d4ca1b16554ae711ef) published all 18 model–task pairs on 30 December 2026. The [dataset update](https://github.com/HeuristicML/HeuristicML/tree/12def398e4b672c9ae50d4c8961018619fb6e462) added citations. In this update, we rebuilt all 17 programs and reproduced 13 of 16 scores exactly. The same program ran out of memory twice.

The [program catalogue](https://github.com/HeuristicML/HeuristicML/blob/24ccd0c3a79d170e395f1f32200583aa53554e7d/trials/README.md) retains the original 16 blind grades, of which 14 qualified. Two scored submissions failed method review. The program that ran out of memory also failed review. One attempt ended in a refusal before submission.

The website downloads contain the 18 published attempts. The [repository CSV](https://github.com/HeuristicML/HeuristicML/blob/24ccd0c3a79d170e395f1f32200583aa53554e7d/suites/ml-classics/results.csv) retains the 36 planned positions. The 18 second starts are outside this snapshot. Rows marked `planned` have no grade, usage or receipt. See [the field definitions](https://github.com/HeuristicML/HeuristicML/blob/24ccd0c3a79d170e395f1f32200583aa53554e7d/suites/ml-classics/INTERFACE.md#published-waves) and [offline checks](https://github.com/HeuristicML/HeuristicML/blob/24ccd0c3a79d170e395f1f32200583aa53554e7d/docs/VERIFY.md#1-verify-published-records-offline).

The [independent replay report](https://github.com/HeuristicML/HeuristicML/blob/24ccd0c3a79d170e395f1f32200583aa53554e7d/research/studies/authoring/ACCEPTANCE.md) covers all delivered programs. The original blind grades remain authoritative.

The earlier [pilot](https://github.com/HeuristicML/HeuristicML/blob/24ccd0c3a79d170e395f1f32200583aa53554e7d/evidence/README.md) limited responses or tool calls, used unequal follow-ups and included a revision with inherited source. Never merge those starts with ML Classics. The published historical full-test SEVIR extension uses 12,159 windows. The cross-lab comparison uses 256 events, one window per event. Flickr8k uses a new private assignment in this release. Historical labels and submission identities remain associated with the original protocol.

The optional [Harbor adapter](https://github.com/HeuristicML/HeuristicML/blob/24ccd0c3a79d170e395f1f32200583aa53554e7d/integrations/harbor/README.md) includes a local demo, six task packages generated on demand and a tool for comparing direct and Harbor results. The reported campaign used the original ML Classics controller directly.

See [study methods](https://github.com/HeuristicML/HeuristicML/blob/24ccd0c3a79d170e395f1f32200583aa53554e7d/suites/ml-classics/METHODS.md), [verification](https://github.com/HeuristicML/HeuristicML/blob/24ccd0c3a79d170e395f1f32200583aa53554e7d/docs/VERIFY.md) and [conditions for adding a task or changing a grader](https://github.com/HeuristicML/HeuristicML/blob/24ccd0c3a79d170e395f1f32200583aa53554e7d/CONTRIBUTING.md).
