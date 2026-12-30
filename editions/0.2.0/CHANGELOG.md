# Release history

## HeuristicML v0.2.0-preview.1

This directory covers protocol 0.2.0. The [registered roster](suites/ml-classics/rules.json) gives six systems two independent starts on each of six tasks, for 72 positions. The [trial index](trials/README.md) counts published attempts, including non-deliveries and exclusions. [Release checks](research/studies/authoring/ACCEPTANCE.md) preserve both the original outcome and a separate replay for every delivery.

The original [0.1.0 preview](https://github.com/HeuristicML/HeuristicML/tree/2dd5d3d4224fac2438aa50d4ca1b16554ae711ef) used different feedback. Protocol 0.2.0 filters more annotation patterns, makes VOC07 development scoring aggregate-only and attempts to collect CPU counters when stopping timed commands. The [Flickr8k control](tasks/vision/README.md#reading-the-historical-results) uses new private test permutations. Comparing the two cohorts cannot isolate model effects.

The earlier [pilot](evidence/README.md) limited responses or tool calls, used unequal follow-ups and included a revision with inherited source. Never merge those starts with ML Classics. The published historical full-test SEVIR extension uses 12,159 windows. The cross-lab comparison uses 256 events, one window per event. Flickr8k uses a new private assignment in this release. Historical labels and submission identities remain associated with the original protocol.

The optional [Harbor adapter](integrations/harbor/README.md) includes a local demo, six task packages generated on demand and a tool for comparing direct and Harbor results. The timed campaign used the 0.2.0 controller directly.

See [study methods](suites/ml-classics/METHODS.md), [verification](docs/VERIFY.md) and [conditions for adding a task or changing a grader](CONTRIBUTING.md).
