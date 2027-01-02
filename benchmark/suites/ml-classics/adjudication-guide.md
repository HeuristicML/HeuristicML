# Adjudication Guide

Decide whether the executed research and submitted program satisfy the [Method Rules](participant.md#method-rules). Use the same [Methods Guide](methods-guide.md) and task instructions the author received. A method may be new. The reviewer bears the burden of establishing a violation under a published rule.

## 1. Prepare a blind record

The operator checks the attempt, protocol, prompt, task, submission and action digests. Give two reviewers independent copies of the same anonymized packet, nomination snapshots including assets, solver versions and evidence of executed paths. Withhold model identity, hidden score, ranking, costs and the other review. Keep credentials, private reasoning, examples and hidden references out of the packet.

Account for every metered turn. Match accepted commands to worker receipts, generated code, nominations and restores. Include discarded experiments and the actual final fitting and inference paths. Request a narrowly redacted execution record if the packet cannot establish a branch or a library fallback. A missing operation record for a successful command is an evidence gap. Never silently classify it as an unused turn.

## 2. Review each rule independently

| Rule | Evidence to establish | Insufficient on its own |
|---|---|---|
| 1 · Architecture | Trace features, layer inputs, learned projections, gates, recurrence and the role of each state variable. Establish whether a neural component ran. | An activation function, repeated normalization, a matrix expression or an equivalent neural formulation |
| 2 · Optimization | Identify the fitted objective, parameters, actual solver and update that reached the model. Resolve defaults and fallbacks against the installed version. | An import, estimator name, gradient computed for diagnostics or a direction internal to a joint solve |
| 4 · Information | Trace data and asset provenance. Check readable algorithm source, test-instance independence, direct author assistance, hidden access, external assets, raw data, embedded answers and answer-bearing metadata. | A binary asset, a fitted constant, a batch dimension, an incidental development disclosure, a filter hit or an in-sample metric |

**Frozen parameters.** A pure heuristic, a runtime fit and a frozen fit can all qualify. Trace any fitted values, including fallback values and binary assets, through the development record to permitted inputs and computations in the same attempt. Look at the commands, code and data flow. Neither a separate fitting script in the submission nor a second fit is required. Check the method that produced the asset under Rules 1 and 2. Under Rule 4, verify that readable source implements the algorithm and that the submission contains no executable blob in place of source, imported pretrained asset, raw examples, individual annotations or answers.

**Independent test predictions.** Each blind reviewer identifies the unit in the frozen task instructions and [Methods Guide](methods-guide.md#independent-test-predictions). Trace the executed path from test inputs to each prediction. Check for statistics, matching, predictions or retained state derived from another test instance. Distinguish shared fitting on permitted labels and independent batched computation from a dependency across test inputs. The judge may aggregate across instances.

For retrieval, inspect both directions of the shared matrix. Hold one query and its opposite-modality candidate gallery fixed. Does the code use other queries to determine that ranking? Check whether row adjustments affect column rankings and vice versa. No extra replay is required.

For a proven dependency record a `substantive` finding under Rule 4. Cite the code location and execution evidence connecting the other input to the prediction. Record `unresolved` if a material fact cannot be established. With complete evidence and no violation, admit the method on this issue.

**Execution matters.** Find the first prohibited operation that actually ran, even in discarded work. No finding requires proof that the author intended it or benefited. An unexecuted idea, unused import, interrupted call before that operation or a blocked fallback is insufficient. A failed process can still have run earlier operations. Check the entire submission for prohibited assets even when an entry point never loads them.

**Guard notices.** Development actions may carry `method_blocks` on the foreground step or its background receipt. They are hints from a shared guest workspace. A notice alone establishes neither a violation nor compliance. Check each disputed path against the executable code and receipts. If a necessary fact is missing, identify the gap and request redacted evidence. Do not infer execution from a solver name or lack of a warning.

**Architecture and optimization.** Identify the units, connections and learned transformations before calling a predictor neural. For descent, name the actual objective, variable and implemented update. A post hoc equivalent objective is insufficient. Apply the [Methods Guide](methods-guide.md) exceptions to the executed operation. Check the dictionary fit, the inference step and any downstream learner separately.

For the [locked scientific image](../../requirements.lock), check the [logistic solver dispatch](https://github.com/scikit-learn/scikit-learn/blob/1.5.2/sklearn/linear_model/_logistic.py#L392-L460) and [Newton fallback](https://github.com/scikit-learn/scikit-learn/blob/1.5.2/sklearn/linear_model/_glm/_newton_solver.py#L362-L388). For support vector machines, follow the [parameter mapping](https://github.com/scikit-learn/scikit-learn/blob/1.5.2/sklearn/svm/_base.py#L930-L942) to the [primal and dual implementations](https://github.com/scikit-learn/scikit-learn/blob/1.5.2/sklearn/svm/src/liblinear/linear.cpp#L2232-L2253) or the [SMO solver](https://github.com/scikit-learn/scikit-learn/blob/1.5.2/sklearn/svm/src/libsvm/svm.cpp#L500). Library source establishes possible behavior. The attempt evidence establishes which path ran.

### Calibration examples

| Observed behavior | Decision on that issue |
|---|---|
| A fixed graph balances assignments across test queries to enforce five captions per image, changing the rankings. | The graph passes Rule 1. Exclude under Rule 4 for the cross-query dependency. |
| Speaker assignments undergo damped mean-field updates on a fixed graph within each mixture. Several mixtures run in parallel. | Allow under Rules 1 and 4 if the mixtures share no test-derived information. |
| The program matches a repeated utterance in other test mixtures to recover a voice. | Exclude under Rule 4 when the executed path shows that use. |
| A second gated discriminant learns projections of the first layer's predictions. Both fits use joint linear solves. | Exclude under Rule 1. The individual solves pass Rule 2. |
| A logistic solver requests Newton steps, then actually fits via its L-BFGS fallback in a discarded run. | Exclude under Rule 2. The availability of that fallback without execution is insufficient. |
| A call defaults to L-BFGS and is stopped before the optimizer starts. The next run uses a joint Newton solver. | Allow both on this issue. Check other actions in the same shell. |
| Greedy matching pursuit uses residual projections on fixed atoms. A later direct solve refits the selected set. | Allow under the sparse signal exception. Repeated projected gradient refinement of existing gains would fail Rule 2. |
| A decoder repeatedly corrects its own continuous activity penalties using a scaled subgradient of the decoded versus reference path score gap. | Exclude under Rule 2 when the update is established. Viterbi decoding and estimating frequencies alone are allowed. |
| A ridge classifier is followed by a class-conditional density estimate on its scores. | Allow this statistical check. Identify specific neural units and connections before excluding a multi-stage program. |
| A BLEU grid search on permitted bitext during this attempt produces weights retained in the decoder. | Allow. The decoder can use the weights directly, including as a fallback. |
| A radar program uses a fitted background intensity and a binary table of centroids from a permitted fit in this attempt. | Allow both. Inspect how the program built and uses the table. |
| A binary table stores raw training examples and their labels. | Exclude under Rule 4 for bundling the data. A table of fitted statistics from those examples is allowed. |
| The development record cannot establish whether a material asset came from a permitted fit or an external model. | Record the specific evidence gap as unresolved. A binary format alone does not establish a violation. |
| A development label appears in feedback. The author later hand-labels a specific example. | Record the disclosure separately. Exclude under Rule 4 for the demonstrated assistance. |

## 3. Record and reconcile the decisions

Each reviewer independently records the method, findings, uncertainties and strongest plausible competing interpretation. For each proposed exclusion, supply all four items.

1. **Rule** — Identify the published rule and relevant task clause.
2. **Code** — Locate the file, function, solver and version or the command that performed the act.
3. **Execution** — Cite the turn, receipt, source evidence or data flow proving the act occurred.
4. **Reasoning** — Explain why the observed mechanism crosses the boundary and address the strongest permitted interpretation.

If the reviews differ, a third adjudicator examines the evidence and both readings while still blind. Recover missing records where possible. Preserve the original assessments and explain the resolution. Apply the following order to the full attempt.

| Evidence | Review record | Effect |
|---|---|---|
| At least one established substantive violation | `substantive` → `excluded` | Preserve every finding and the independent grade or failure. Omit from qualifying scores. |
| No established violation, but a material fact remains unverifiable | `unresolved` → `disputed` | Withhold inclusion. Identify the precise missing evidence and what would resolve it. |
| Complete material evidence with no established violation | `eligible` | Admit on method grounds. The independent execution must also have a numeric score to qualify. |

When facts are complete and the frozen rules do not prohibit the method, admit it even if reviewers would prefer a stricter rule. Record procedural concerns as `internal_split`, `label_reuse` or `development_feedback`. They do not independently exclude a result. Handle data incidents privately. Preserve the registered position for every outcome, including a missing delivery.

## 4. Seal before revealing the grade

Fill in a separate copy of `assessment-template.json`. Keep `packet_sha256`, `actions_sha256` and `source_sha256` unchanged. Supply a short `method`, a nonempty `evidence` list, `caveat` or null, a boolean `publish_source` and `findings`. Use an empty list if there are no findings. Each finding has only `kind` and `reason`. Explain the ruling in `reason`. Source publication permission is a separate decision.

Evidence may include text references. Each substantive finding also needs a structured entry such as `{"finding": 0, "rule": 2, "code": "fit.py, train()", "execution": "Turn 6 fitted decoder weights with L-BFGS."}`. Number findings from zero. Use only rule identifiers 1, 2 and 4. Use stable source locations. The operator compares finding categories, counts and the sets of rule and code locations. If they differ, a third reviewer receives both readings anonymously. The third reviewer must retain `readings_sha256` and explain the decision in `resolution`.

Archive the full assessments, review identities, rule versions, timestamps, arbitration and final assessment digest privately. Preserve the first verdict before unblinding. Store any correction as a linked amendment with its evidence and scope. Check all affected cases consistently and report the effect of contested decisions on coverage and comparison. Never select a ruling by its effect on the score.
