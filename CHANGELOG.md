# Release history

## HeuristicML v0.1.0-preview.3

> **Early Research Preview**
>
> HeuristicML is an ongoing research project. We are sharing it early to invite experimentation and feedback. Tasks, evaluation protocols, and results are preliminary and subject to change.

The snapshot identifier is `v0.1.0-preview.3`. The [ML Classics protocol](suites/ml-classics/rules.json) and its frozen trial records use `0.1.0`. Report both identifiers when citing a score.

The [website](https://heuristicml.org/) first reported 18 starts on 30 December 2026. This repository snapshot preserves those records and adds the second independent start for every model and task. The [36 starts](trials/README.md) produced 34 programs, 32 numeric grades and 28 qualifying grades.

The [CSV](suites/ml-classics/results.csv) includes every attempt. Each model–task pair has a mean only when both grades qualify. The [release checks](research/studies/authoring/ACCEPTANCE.md) compare a separate rebuild with each delivery's original gate.

The [independent replay report](research/studies/authoring/ACCEPTANCE.md) covers all delivered programs. The original blind grades remain authoritative.

The earlier [pilot](evidence/README.md) limited responses or tool calls, used unequal follow-ups and included a revision with inherited source. Never merge those starts with ML Classics. The published historical full-test SEVIR extension uses 12,159 windows. The cross-lab comparison uses 256 events, one window per event. Flickr8k uses a new private assignment in this release. Historical labels and submission identities remain associated with the original protocol.

The optional [Harbor adapter](integrations/harbor/README.md) includes a local demo, six task packages generated on demand and a tool for comparing direct and Harbor results. The reported campaign used the original ML Classics controller directly.

See [study methods](suites/ml-classics/METHODS.md), [verification](docs/VERIFY.md) and [conditions for adding a task or changing a grader](CONTRIBUTING.md).
