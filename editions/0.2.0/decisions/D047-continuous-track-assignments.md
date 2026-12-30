# D047 · Repeated soft assignments in speech separation

30 December 2026 · ML Classics 0.2.0 · Disputed method

**Decision.** Keep one speech attempt disputed. Its source, first outcome, verification result and cost remain in the record. Its grade does not enter a qualifying mean. The [method rules](../suites/ml-classics/participant.md#method-rules) apply to discarded approaches and warn about recurrent nonlinear graph updates.

**What ran.** In step 38 the program built a symmetric graph for each mixture. Vertices represented short pitch tracks. Pitch and speaker similarities favored common assignments and overlap penalized them. The diagonal was zero. The program started from the signs of a leading eigenvector scaled to 0.8. At each of 15 rounds it updated the whole continuous assignment vector together. For graph S and temperature T the update was

$$
m_{t+1}=0.5m_t+0.5\tanh(Sm_t/T).
$$

The final assignments set the contribution of the two components during waveform synthesis. We verified completed development results for all three temperatures, 50, 150 and 400, on 200 mixtures. These results establish execution. They do not establish convergence or optimality.

**Two readings.** The graph stays fixed for each mixture. Taking the interaction matrix as S divided by twice the temperature and the external field as zero gives the [Ising mean-field equation in Jain et al., equation 3](https://proceedings.mlr.press/v75/jain18b/jain18b.pdf#page=5). The update averages its proposal with the previous state. The same equation also describes [recurrent units with a leak rate of one half](https://www.ai.rug.nl/minds/uploads/PracticalESN.pdf#page=2) when the recurrent matrix is S divided by T and the input term vanishes. We found no evidence of an independently trained recurrent matrix or gradient fitting of its parameters.

This is a substantive ambiguity. As in [the retrieval case](D040-assignment-recurrence.md), the soft predictions repeatedly feed back through a graph. Both interpretations describe the executed computation. The reviewer and two independent checks favored a disputed status.

**What shipped.** The program selected at step 56 uses binary label flips to improve a fixed quadratic score. It applies a single confidence transform to the margins after the discrete search. It does not feed those continuous values back into the search. We accept this part in isolation. An explicitly identified five-fold comparison on development data in step 50 informed method selection. The selected program fits on training labels. The development comparison cannot serve as a fresh evaluation.

Revisit if a later protocol explicitly permits a class of fixed-graph variational methods or prohibits all such nonlinear prediction feedback.
