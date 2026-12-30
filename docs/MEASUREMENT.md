# Reading the results

Each [task](../suites/README.md) has its own metric, dataset and baseline. Compare programs within a task under the same time limit and data permissions. Lower bits per byte wins on enwik8. Higher scores win on the other five tasks.

There are [two independent starts](../trials/README.md) per model and task. Both attempts count even if the program was missing, could not run or failed review. A single qualifying score is shown as 1/2. Two qualifying scores yield their arithmetic mean. This is descriptive evidence about the served model and controller. Two starts give little precision about the next one.

| Question | Evidence |
|:--|:--|
| What did the agent write? | Each program links to its selected source and a method summary. |
| Did it qualify? | The [review](ELIGIBILITY.md) checks the methods and information the agent used. |
| How much did development cost? | The [usage summary](../research/studies/authoring/README.md) includes unsuccessful attempts. |
| Does the program give the same result again? | [Replay the submitted source](VERIFY.md#3-replay-a-published-timed-trial) with the same data, evaluator and resource limits. |

The [pilot](../evidence/README.md) used different development budgets and a different retrieval assignment. Its full SEVIR results cover 12,159 windows. The timed comparison uses one window each from 256 events.

## Related evaluations

- Jiayi Weng's [Learning Beyond Gradients](https://trinkle23897.github.io/learning-beyond-gradients/) and [Beating Neural Nets with Code](https://trinkle23897.github.io/beating-neural-nets/) motivate the question. [Heuristic-NLP](https://heuristic-nlp.github.io/), also released as [PureCode-NLP](https://github.com/bruno686/PureCode-NLP/tree/6a658cbe393c3e06a19ae08485485f4ff83d258f), compares ten agents on 15 NLP datasets. Its [leaderboard](https://github.com/heuristic-nlp/heuristic-nlp.github.io/blob/50659b404cc4204c4939527e73ab46f8e98f02fd/aggregate_results.py#L62-L76) takes the best iteration for each dataset. Each ML Classics start selects a single program before receiving a hidden grade.
- [ControlHarbor](https://arxiv.org/html/2611.16867v1#S2) gives coding agents one hour to write controllers without neural networks or gradient-based learning. It grades them on held-out seeds. ML Classics evaluates whole programs on established machine learning tasks.
