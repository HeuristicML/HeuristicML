# Which Earthformer?

The control uses the authors' [SEVIR v1 configuration](https://github.com/amazon-science/earth-forecasting-transformer/blob/7732b03bdb366110563516c3502315deab4c2026/scripts/cuboid_transformer/sevir/earthformer_sevir_v1.yaml#L59-L119)
at revision `7732b03bdb366110563516c3502315deab4c2026`. The [wrapper](../../../../runs/diagnostics/earthformer/train.py#L21-L33)
checks the source and YAML digests, sets `block_units=None` as in the
[official defaults](https://github.com/amazon-science/earth-forecasting-transformer/blob/7732b03bdb366110563516c3502315deab4c2026/scripts/cuboid_transformer/sevir/train_cuboid_sevir.py#L237-L247),
expands the axial and cross-attention patterns over both scales and calls the
[same constructor](https://github.com/amazon-science/earth-forecasting-transformer/blob/7732b03bdb366110563516c3502315deab4c2026/scripts/cuboid_transformer/sevir/train_cuboid_sevir.py#L53-L123).
Weights are initialized from scratch. The seven-output variant preserves the
mean projection as its last channel and adds six event regressors.

[Table 6 of the paper](https://arxiv.org/pdf/2207.05833#page=9) lists 15.1M
parameters and 0.4419 CSI-M. [Table 9](https://arxiv.org/pdf/2207.05833#page=18)
shows two blocks at each encoder and decoder scale. The pinned YAML specifies
one at each and disables the first decoder self-attention. The upstream
[decoder](https://github.com/amazon-science/earth-forecasting-transformer/blob/7732b03bdb366110563516c3502315deab4c2026/src/earthformer/cuboid_transformer/cuboid_transformer.py#L2234-L2270)
reduces the self-attention depth by one at the coarsest scale with this setting.
We counted the trainable elements once each, excluding buffers, in four CPU
constructions. Only the seven-output configuration was trained in this study.

| Parameter group | Pinned v1 | Seven outputs | Depth 2 at both scales | Depth 2 plus first decoder self-attention |
|---|---:|---:|---:|---:|
| Initial CNN and patch merges | 357,008 | 357,008 | 357,008 | 357,008 |
| Encoder blocks, 32 × 32 | 1,086,940 | 1,086,940 | 2,173,880 | 2,173,880 |
| Encoder blocks, 16 × 16 | 4,335,708 | 4,335,708 | 8,671,416 | 8,671,416 |
| Encoder downsampling and global projection | 165,120 | 165,120 | 165,120 | 165,120 |
| Initial global vectors, positional embeddings and latent projection | 87,936 | 87,936 | 87,936 | 87,936 |
| Decoder self-attention blocks, 16 × 16 | 0 | 0 | 2,367,324 | 4,734,648 |
| Decoder self-attention blocks, 32 × 32 | 594,268 | 594,268 | 1,188,536 | 1,188,536 |
| Decoder cross-attention blocks, 16 × 16 | 789,188 | 789,188 | 1,578,376 | 1,578,376 |
| Decoder cross-attention blocks, 32 × 32 | 198,084 | 198,084 | 396,168 | 396,168 |
| Decoder upsampling between scales | 295,040 | 295,040 | 295,040 | 295,040 |
| Final CNN and upsampling | 750,368 | 750,368 | 750,368 | 750,368 |
| Output linear layer | 17 | 119 | 17 | 17 |
| **Total** | **8,659,677** | **8,659,779** | **18,031,189** | **20,398,513** |

The [inventory](architecture.json) includes a digest of the named tensor shapes
for each construction. Depth and the first decoder operation account for large
differences but do not reproduce 15.1M. Other details also differ. For example,
the [initial encoder](https://github.com/amazon-science/earth-forecasting-transformer/blob/7732b03bdb366110563516c3502315deab4c2026/src/earthformer/cuboid_transformer/cuboid_transformer.py#L2599-L2625)
uses 4, 16 and 32 normalization groups for the three channel widths, while
Table 9 lists 16 throughout. Group count alone does not change the number of
affine parameters. We did not search configurations for a numerical match.
The precise original training architecture remains unresolved.

[Table 10](https://arxiv.org/pdf/2207.05833#page=19) lists batch size 64 and
weight decay 0.00001. The [pinned training configuration](https://github.com/amazon-science/earth-forecasting-transformer/blob/7732b03bdb366110563516c3502315deab4c2026/scripts/cuboid_transformer/sevir/earthformer_sevir_v1.yaml#L25-L43)
uses batch size 32 and zero weight decay. We keep the latter and run the full
100 epochs to equalize selection opportunities. The paper's full-data score
remains historical context for a separate experiment.
