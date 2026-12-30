# Contributing to ML Classics

A useful issue tells us what an author saw, what the program did and which measurement changed. For a reproducibility report, include the task, protocol version, operating system and architecture, image ID, preparation and scoring commands, observed grade and expected range. Describe any resource ceiling reached. Keep raw traces, private mappings, provider IDs, secrets and dataset examples off GitHub.

## Report a result

Start with the [operator guide](docs/OPERATORS.md). Give each independent attempt a new context and an empty workspace. State the model, effort, harness, time limit, feedback policy and nomination rule. Include every attempt, including failures. Report native scores, eligibility, API usage and execution costs separately. Keep exploratory runs distinct from the timed comparison. There is no official combined rank.

## Propose a task

Begin with a historical evaluation that retains its meaning under the two method exclusions. Identify the original dataset, split, evaluator, source terms and information available to the program. Explain a design decision that a more capable agent could improve. Identify shortcuts, overlapping examples, a simple comparator and a strong reference. Give the expected cost of repeated development and replay.

A task includes a public instruction, a deterministic data recipe or recorded private permutations, a baseline, a separate prediction parser and judge, documentation and tests. Test a nontrivial imperfect prediction against the original evaluator or an independent calculation. Include an equivalent prediction that should retain its grade and a malformed prediction that should fail. Test isolation, exact denominators, runtime and the effect on any historical comparison.

## Change the protocol

Attach a small reproduction and identify affected releases. For a judge fix, keep the original receipts and rescore all affected predictions if available. If the change affects the prompt, development conditions, data or selector, document the difference and version the comparison. Never modify a submitted program in place. A repair is a distinct revision with lineage and an additional cost.

Run the [checks](docs/VERIFY.md) from a clean tree. Keep general tests free of API calls and corpus downloads. Document data-dependent checks separately.
