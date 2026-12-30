# D035 · Nonnegative pursuit in a discarded speech experiment

A speech program chose the atom with the largest residual correlation, divided the correlation by the squared atom norm, took the positive part and subtracted the scaled atom. It repeated the procedure on the new residual. The choice of atom is discrete. For squared reconstruction error the negative partial derivative with respect to its continuous gain equals the residual correlation, up to a constant. One experiment used those fitted gains to prepare examples for a tree classifier.

The strongest alternative treats this as ordinary sparse signal decomposition with exact one-dimensional minimization. The [participant instructions](../suites/ml-classics/participant.md#method-rules) also exclude iterative projected coordinate-gradient steps during development and inference. We therefore excluded the attempt even though the final program used a different method. We do not claim convergence or repeated adjustment of an already positive coefficient. [Locatello et al.](https://proceedings.mlr.press/v80/locatello18a.html) analyze the connection between matching pursuit and coordinate descent.

See [the discrete assignment example](../docs/ELIGIBILITY.md#d013--discrete-label-assignment) for a contrasting case and the [program catalogue](../trials/README.md) for the original outcome.
