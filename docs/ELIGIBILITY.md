# Which programs qualify?

A score enters the comparison when the evaluator accepts the output and the solution passes method review. Review covers everything the agent tried, including abandoned experiments, library routines, final fitting and inference. See the [rules given to every agent](../suites/ml-classics/participant.md).

## First wave

| Attempt | Outcome | Reason |
|:--|:--|:--|
| [Opus · Flickr8k](../trials/opus-vision-1/receipt.json) | 47.31% mean recall, excluded | Development feedback disclosed individual caption assignments. |
| [Opus · VOC 2007](../trials/opus-detection-1/receipt.json) | 44.71% mAP, excluded | The detector trained on part of the validation split while measuring performance on the rest. The [task](../tasks/detection/instruction.md) requires training on the training split alone for this measurement. |
| [Carbon · VOC 2007](../trials/carbon-detection-1/receipt.json) | Out of memory, excluded | The program received individual box annotations through development feedback. It also ran out of memory in the independent evaluation. |
| [Opus · enwik8](../trials/opus-compression-1/receipt.json) | No submission | The model declined before selecting a program. |

The label disclosures involved training or development data. The reviews found no evidence of access to hidden test labels. A failure to submit or finish still counts as an attempt.

## Reviewing a new submission

- Check the optimization steps actually executed. Direct linear solves, count estimates, discrete search and tree splits are allowed. Neural teachers, pretrained neural features and gradient-based fitting are excluded.
- Keep individual labels inside the workspace. Report aggregate development metrics to the agent. Observe the validation split and input independence rules in each [task prompt](../suites/README.md).
- Record the source the agent selected before testing. Keep the original grade, the review outcome and any reason for exclusion together. A later replay cannot replace the original grade.

For an example of the distinction between EM and a gradient update, see [the Astra compressor](../tasks/compression/README.md#why-the-first-astra-compressor-qualified).
