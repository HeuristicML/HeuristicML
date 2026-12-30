# Release history

## HeuristicML · First-wave preview

> **Early Research Preview**
>
> HeuristicML is an ongoing research project. We are sharing it early to invite experimentation and feedback. Tasks, evaluation protocols, and results are preliminary and subject to change.

This untagged preview contains all first-wave grades. Cite the commit you used. The tag `v0.1.0-preview.1` will follow the [separate reproduction check](research/studies/authoring/ACCEPTANCE.md). The [ML Classics protocol](suites/ml-classics/rules.json) and frozen trial records use `0.1.0`.

The [website](https://heuristicml.org/) published the first wave on 30 December 2026. This snapshot covers all 18 model–task pairs. The [program catalogue](trials/README.md) links to 17 submitted programs and 16 blind grades. Fourteen grades qualified. Two scored submissions failed method review. One additional program ran out of memory and failed review. One attempt ended in a refusal before submission.

The website downloads contain the 18 published attempts. The [repository CSV](suites/ml-classics/results.csv) retains the 36 planned positions. The 18 second starts are outside this snapshot. Rows marked `planned` have no grade, usage or receipt. See [the field definitions](suites/ml-classics/INTERFACE.md#published-waves) and [offline checks](docs/VERIFY.md#check-the-first-wave).

The earlier [pilot](evidence/README.md) limited responses or tool calls, used unequal follow-ups and included a revision with inherited source. Never merge those starts with ML Classics. The published historical full-test SEVIR extension uses 12,159 windows. The cross-lab comparison uses 256 events, one window per event. Flickr8k uses a new private assignment in this release. Historical labels and submission identities remain associated with the original protocol.

The optional [Harbor adapter](integrations/harbor/README.md) includes a local demo, six task packages generated on demand and a tool for comparing direct and Harbor results. The reported campaign used the original ML Classics controller directly.

See [study methods](suites/ml-classics/METHODS.md), [verification](docs/VERIFY.md) and [conditions for adding a task or changing a grader](CONTRIBUTING.md).
