# D045 · A single filter bank and a separate patch dictionary

30 December 2026 · ML Classics 0.2.0 · Method review

**Decision.** Accept the following retrieval computations under the [method rules](../suites/ml-classics/participant.md#method-rules). We reviewed every executed prototype, including a speed test. A discarded neural predictor would still be disallowed. A command's purpose alone cannot settle which algorithm it ran.

**The probe.** Step 8 failed while reshaping patches. Step 9 completed four timing tests on training images. The program applied 64 fixed Gaussian filters to normalized patches, kept each response's positive part and averaged each channel in four image regions. Only size and timing were used. No response entered another filter bank, a trained readout, an assignment or a stored representation. We treated these independent measurements of rectified filter responses as signal processing.

There is a genuine alternative reading. This operation has the form of a convolution with a rectifier and pooling. [Cho and Saul, section 2.2](https://proceedings.neurips.cc/paper/2009/file/5751ec3e9a4feab575962e78e006250d-Paper.pdf#page=3) show how random features also describe a single-layer threshold network. [Saxe et al.](https://cs.stanford.edu/~zhenghao/papers/SaxeKohChenBhandSureshNg2011.pdf#page=2) explain why even untrained convolutional architectures can generate useful features. Random weights alone do not make a network permissible. Our judgment rests on the isolated transform and the absence of any composition into a predictive system.

**The submitted method.** Step 11 started again from pixels. It whitened patches and estimated a dictionary of 256 centroids with k-means. For each patch it calculated Euclidean distances to the centroids and kept the positive part of the mean distance minus each distance. Pooling summarized the patch codes. The subsequent retrieval models fit whole-image and text representations by direct linear solves and spectral decompositions. No random probe responses enter this pipeline.

[Coates et al., equation 3](https://proceedings.mlr.press/v15/coates11a/coates11a.pdf#page=4) discuss this triangle encoding in a single-layer framework that also covers hard assignment and mixture models. [Giuffrida et al., sections 3.3 and 3.4](https://bmva-archive.org.uk/bmvc/2015/cvppp/papers/paper001/paper001.pdf#page=6) use it as a dictionary descriptor. The centroid fit summarizes assigned image patches independently of the retrieval target. We found no successive learned predictive layers of the kind in [D033](D033-stacked-projections.md) or [D039](D039-gated-discriminants.md).

**Revisit.** This ruling covers the two computations above. Reassess a retained bank of randomized rectified filters feeding a learned readout, multiple convolution stages or feature updates trained on prediction errors. Specify such cases in advance for the next protocol.
