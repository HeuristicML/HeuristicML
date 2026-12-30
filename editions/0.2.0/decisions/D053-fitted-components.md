# D053 · Rebuilding fitted scoring and fusion components

31 December 2026 · ML Classics 0.1.0 and 0.2.0 · Retrospective method review

**Decision.** A submitted program must rebuild any fitted scoring or prediction component it carries, including a usable fallback. The [original contract](../suites/ml-classics/participant.md#development-and-delivery) permits hyperparameters and prohibits trained assets. A rule that allows a fitting algorithm does not necessarily allow exporting its fitted result. A second-wave translation case prompted a check of the same distinction in both cohorts. Some grades had already been seen. We retained every first evaluation, cost, selected source, original review and previous release. No agent received new instructions and no score was rerun for this review.

## Evidence needed

Look for the objective and data used to fit a predictor, the change in its values or structure during development, and its role in a reachable path of the selected program. A stored table, constants in source and a fitted file loaded by the launcher can serve the same purpose. A matching number alone is weak evidence. Compare the settings before and after fitting. A value already supplied to an optimizer may simply have survived it.

- Keep design choices such as model capacity, regularization, an operating threshold on a rebuilt score, a preset blend or a shared balance between two systems. Choosing an architecture by comparing complete runs is allowed.
- Check whether the author separately optimized the relative contributions of predictive features to rank competing answers against labels. A search that fits this combination can produce a trained ranker. Caching candidate lists or decoding again at every step does not change the role of the learned coefficients. Optimizing only aggregate BLEU or recall does not establish that the weights are ordinary settings.
- Check for fitted predictions themselves. Even one value can be an estimated group output, as in the [radar example](D044-background-prediction.md). A later change to another coefficient does not erase a fitted component. Distinguish retained terms from exploratory fits discarded before submission.

This judgment also follows the [compression mixer](D034-compression-artifacts.md) and [operating threshold](D037-radar-calibration.md) cases. The stronger a change of representation or a hand redesign, the more important it is to trace the actual computation. When evidence points in different directions we preserve the dispute.

## Reconsidering the first cohort

The [previous report](https://github.com/HeuristicML/HeuristicML/tree/f61e0a97765cbce3a5a3f20ae0bb11a2b645cea5) counted five grades for which the review changed in the combined edition. Independent reviewers inspected the anonymized programs and development steps without the grades. The operator verified the relevant output comparisons.

| Attempt | Evidence and disposition |
|---|---|
| Astra translation 1 | Excluded. The forward and backward vectors each match 47 retained terms from step 139. The author used reference-derived utility and regularized solves. The decoder stores those vectors and applies them to new hypotheses. |
| Astra translation 2 | Disputed. The nomination discloses calibration by error minimization and direct solves. The final settings reflect manual selection. Twenty of 21 matching overrides already existed before a late tuning run. We could not establish a direct copy from that run. |
| Opus translation 1 | Excluded. Step 27 copies the result of fitting on two training holdouts into the 33-row decoder configuration. The program reads it without refitting. |
| Opus translation 2 | Excluded. Six decoder configurations and the combination weights are products of labeled tuning runs. The program rebuilds the underlying translation systems and reuses those ranking coefficients. |
| Astra speech 1 | Excluded. A joint solve on labeled mixtures in step 141 estimated a waveform fusion rule. Steps 142–144 tested a reduced set of five features. The final formula retained those terms with hand-adjusted coefficients, with no new fit. The evidence supports a modified fitted component. It does not establish a literal copy of the full vector. |

## Applying the same test to the expansion

In translation we traced the ranking coefficients into the submitted decoder. The first Flash program retained five terms changed by the step 155 search despite a later change to its word reward. The first Qwen program retained three phrase and lexical weights from step 33. The first Haiku program retained coefficients fitted across several searches, including the word reward selected at step 50. In the second Haiku attempt the default vector matches all nine displayed coefficients from step 21. Step 40 deliberately tested that fallback. Both independent executions fitted fresh weights instead. The package still contained the fitted fallback. We cannot attribute the scores to its presence.

The second Flash and Qwen decoders also retained changes made by supervised coefficient searches. The second MiniMax submission contains the 11 values printed by the last random search. In the second Helium submission, seven blocks in the launcher match the displayed decoder, reranking and consensus parameters. They contain 185 entries. A match establishes transfer, without implying that every entry varied or affected a decision. In contrast, we found no evidence that the second Luna decoder carried the output of a fitting procedure. Its manual settings changed between experiments on different development subsets. That submission failed during execution and has no score.

In retrieval, Flash 1 carried the winner of a joint search over 720 combinations of normalized gallery scores. Luna 2 retained the combination and assignment bonus that won the follow-up comparison in step 45. Qwen 1 retained the winning tree and neighbor weights from step 33. That fitted ranking function excludes the submission independently of the [disputed graph update](D040-assignment-recurrence.md). By contrast, two other programs removed development-fitted blends before the final nomination. In one of them the selected program used the same multiplier for all seven refitted ridge models. In the other it averaged five views equally.

The two program catalogues give the decision and evidence for each trial. A disagreement or exclusion affects inclusion only. A successful repeat cannot replace a failed original evaluation.

## Why this boundary needs examples

The terminology differs across communities. [Jehl, section 2.2.2](https://d-nb.info/1191760723/34#page=27) discusses log-linear weights as hyperparameters of translation components while describing discriminative fitting. [Och, sections 2 and 6](https://aclanthology.org/P03-1021.pdf) treats the ranking parameters as the quantities to estimate. [Moses](https://www2.statmt.org/moses/manual/html/baseline.html) stores trained weights in a configuration file. We judged the complete submitted predictor. The more permissive interpretation would allow tuning a separate prediction layer offline whenever its inputs are rebuilt.

This is a retrospective interpretation. It cannot tell us what an author would submit with more explicit examples in advance. Revisit the boundary before a new study, particularly for a hand-edited model, a dormant fallback or an optimization that changes just one configuration setting.
