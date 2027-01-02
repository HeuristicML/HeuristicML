# Methods Guide

Check the computation that will actually run, including library defaults and fallbacks. The same rules cover prototypes you discard and the program you deliver. You can invent methods beyond these examples.

**If a call is blocked**, read the reason in `method_blocks`, change the method and continue. The guard stops selected Python calls before the restricted computation. Other commands in the same shell may already have run. Time and turns still count. A final program must run to completion. A successful run still requires review.

## 1. Does any stage use a neural network?

| Allowed | Prohibited |
|---|---|
| Hand-designed filters, spectral transforms, kernel methods, a k-means dictionary with distance-based encoding | A neural feature extractor or teacher, including one with random or frozen weights |
| A single linear or logistic model with a permitted fit, or a finite pool of fixed forecasts combined by posterior probabilities | Stacked, context-gated layers that learn signed projections of earlier predictors, even when each layer uses a direct solve |
| Iterative matching or probabilistic inference on fixed relationships derived from the permitted inputs | A neural message-passing model, recurrent hidden network or fixed neural reservoir with a trained readout |

A second fit can be legitimate. For example, estimate a class score by ridge regression, then compare the other class scores with the distributions observed for true and false matches. A second statistical estimate, a matrix multiplication or a nonlinear transform alone does not establish a neural layer.

For a compressor, distinguish averaging complete probability forecasts from a gated linear network. If context selects several learned weighted sums and a second bank of such units learns to project those scores again, the stacked predictor is prohibited. Training each layer separately or using a direct solve does not change the architecture.

For graph inference, identify the nodes, fixed relations and meaning of the evolving state. You may repeatedly update assignments within the information boundary of Rule 4, for example on a fixed graph of pitch tracks within one mixture. Repetition, a sigmoid or an equivalent neural formulation alone does not decide eligibility. Freezing the weights of a neural architecture does not make it eligible.

## 2. What drives the update?

Identify the quantity being optimized and the direction used to change it. Using the loss gradient, a subgradient or a finite-difference estimate as a descent direction is prohibited, even for a single input. Comparing actual scores across candidate settings is allowed. A sign change or rescaling of a gradient is still a gradient-based update.

Check the concrete solver and any fallback before running it. These examples refer to scikit-learn 1.5.2 in the scientific image. They describe the fitting step alone.

| Operation | Ruling |
|---|---|
| `Ridge(solver="svd")` on dense data, direct least squares, eigendecomposition | Allowed |
| `LogisticRegression(solver="newton-cg")` using the joint Hessian, including Hessian-vector products | Allowed |
| `LogisticRegression()` with the default L-BFGS fit, or `sag` or `saga` | Prohibited |
| `LogisticRegression(solver="newton-cholesky")` | Joint Newton steps are allowed. A fallback to L-BFGS is prohibited. |
| `LinearSVC(penalty="l2", loss="squared_hinge", dual=False)` | The primal joint Newton fit is allowed. The corresponding `dual=True` coordinate updates are prohibited. |
| `SVC` using SMO, gradient boosting, scaled gradient NMF or gradient estimates used for descent | Prohibited |
| Impurity-based bagged trees, gradient-free EM, discrete label search and derivative-free grid search | Allowed |

**Linear algebra.** Image derivatives, diagnostic gradients and intermediate calculations in a joint solve are allowed. This includes conjugate gradients for a linear system and Hessian-vector products for a joint Newton step. Nonlinear conjugate-gradient descent on the training loss is prohibited. So is repeatedly scaling each parameter's gradient by its own curvature while dropping the interactions of a coupled fit.

**Sparse signals.** Matching pursuit may select the atom most correlated with the residual, project the residual onto it and subtract that component. Orthogonal matching pursuit may refit the selected atoms by a joint least-squares solve. This exception covers greedy signal decomposition with a fixed dictionary. It does not cover a coordinate-gradient loop refining existing gains or fitting the dictionary by descent. Check separately how the dictionary was obtained.

**Runtime help.** The pinned Python image intercepts common SciPy and scikit-learn optimization paths, including BFGS, L-BFGS, nonlinear CG, SGD, SAG/SAGA, coordinate descent in elastic net and NMF, multiplicative NMF, SMO and gradient boosting. It also intercepts common scikit-learn neural calls and OpenCV neural, SVM and logistic methods. These checks cannot decide arbitrary Python, native code or architecture questions. Follow the rules in every language and leave the guard enabled.

## 4. Who sees what?

- Fit and tune on permitted training and development labels. A score on examples used for fitting is an in-sample diagnostic.
- Keep examples and individual annotations inside the sandbox. Return aggregate metrics, shapes, code or synthetic diagnostics. Respect filtering. Only the program may derive labels, translations, features and lexicons from examples.
- Use filenames for alignment only. Never query the judge or use hidden references.

### What can I submit?

Submit readable source for your algorithm. You can use a pure heuristic, fit at runtime, load frozen parameters or combine these approaches. For example, a radar forecast can extrapolate motion without fitting anything. You can also estimate a background intensity on permitted data and keep that value in the source.

You may retain translation weights selected by a BLEU grid search, phrase tables, tree splits and leaf values, calibration maps or centroids. They may be constants or separate files, including binary assets. Build them from permitted data in this attempt using allowed methods. Reviewers must be able to trace their origin in your development work. You do not have to repeat the search or fit during evaluation.

Include the entry points and all files you need in one nomination. The limit is 200 regular files and 4 GiB (4,294,967,296 bytes) total across source and assets. Keep raw examples, individual annotations, answers, external data and pretrained assets out of the submission. An executable blob cannot stand in for readable algorithm source.

For compression, both entry points receive the same frozen submission. You may share a model fitted on the development sample. The decoder receives no development data and learns about the test file only through the archive. Minimize **8 × (archive bytes + submission bytes) / input bytes**. Every nominated file counts once, including encoder code and frozen tables. The archive-only rate is diagnostic.

### Independent test predictions

You may share a fit from permitted labeled data and run predictions in batches or in parallel. Keep each prediction independent of other test instances, including their statistics, predictions and state left by earlier calls. The judge can aggregate predictions across the test set.

| Task | What one prediction may use | Prohibited example |
|---|---|---|
| Translation | Every token in one German segment | Updating a dictionary from other test lines |
| Detection | All objects and regions in one image | Normalizing features across test images |
| Speech | One entire mixture to estimate both voices together | Matching a repeated recording across mixtures |
| Radar | One event's history for all lead times | Calibrating a threshold on other test histories |
| Retrieval | One image with all candidate captions, or one caption with all candidate images | Allocating captions across other queries to enforce five matches per image |
| Compression | The entire file for encoding, the archive and frozen submission for decoding | Passing encoder state to the decoder outside the archive |

For Flickr8k, check both directions of the shared matrix. Computing all pairwise similarities at once is fine. A row normalization that uses other captions to change the image ranking for a given caption violates Rule 4, even if every row keeps its own order.

When nominating, the compliance field is a useful place to identify any solver, unusual update or development step that produced a frozen asset.
