# Release history

## HeuristicML v0.1.0-preview.2

> **Early Research Preview**
>
> HeuristicML is an ongoing research project. We are sharing it early to invite experimentation and feedback. Tasks, evaluation protocols, and results are preliminary and subject to change.

The snapshot identifier is `v0.1.0-preview.2`. The [ML Classics protocol](suites/ml-classics/rules.json) and its frozen trial records use `0.1.0`. Report both identifiers when citing a score.

The [website](https://heuristicml.org/) and [first preview](https://github.com/HeuristicML/HeuristicML/tree/2dd5d3d4224fac2438aa50d4ca1b16554ae711ef) published all 18 model–task pairs on 30 December 2026. The [dataset update](https://github.com/HeuristicML/HeuristicML/tree/12def398e4b672c9ae50d4c8961018619fb6e462) added citations. In this update, we rebuilt all 17 programs and reproduced 13 of 16 scores exactly. The same program ran out of memory twice.

The [program catalogue](trials/README.md) retains the original 16 blind grades, of which 14 qualified. Two scored submissions failed method review. The program that ran out of memory also failed review. One attempt ended in a refusal before submission.

The website downloads contain the 18 published attempts. The [repository CSV](suites/ml-classics/results.csv) retains the 36 planned positions. The 18 second starts are outside this snapshot. Rows marked `planned` have no grade, usage or receipt. See [the field definitions](suites/ml-classics/INTERFACE.md#published-waves) and [offline checks](docs/VERIFY.md#1-verify-published-records-offline).

The [independent replay report](research/studies/authoring/ACCEPTANCE.md) covers all delivered programs. The original blind grades remain authoritative.

The earlier [pilot](evidence/README.md) limited responses or tool calls, used unequal follow-ups and included a revision with inherited source. Never merge those starts with ML Classics. The published historical full-test SEVIR extension uses 12,159 windows. The cross-lab comparison uses 256 events, one window per event. Flickr8k uses a new private assignment in this release. Historical labels and submission identities remain associated with the original protocol.

The optional [Harbor adapter](integrations/harbor/README.md) includes a local demo, six task packages generated on demand and a tool for comparing direct and Harbor results. The reported campaign used the original ML Classics controller directly.

See [study methods](suites/ml-classics/METHODS.md), [verification](docs/VERIFY.md) and [conditions for adding a task or changing a grader](CONTRIBUTING.md).
