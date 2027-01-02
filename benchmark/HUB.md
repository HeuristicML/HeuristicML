# Offline Harbor dataset manifest

This optional distribution check is independent of running an agent. Use [the source tasks directly](README.md#run-your-own-harbor-agent).

From a [configured checkout](README.md#try-one-job), export only the reviewed packages chosen for this dataset.

```sh
python -m hlbench hub --task translation --task compression --out "$HML_HOME/dataset"
python -m hlbench hub --task translation --task compression --check "$HML_HOME/dataset"
```

The dataset contains **references to an approved installation**. Keep the matching evaluator, [deployment](CPU.md) and complete selected task directories in the checkout. Run jobs from that checkout with separately prepared inputs. A downloaded task alone can lack the recipe, control program, review guidance, licenses or deployment resources. Vision keeps its required public orders under `tests/` so the file survives Harbor packaging.

The export uses the pinned Harbor [Packager](https://github.com/harbor-framework/harbor/blob/f507d64c702b793ce48b08ce11ab7c95d37b5fc3/src/harbor/publisher/packager.py), [Publisher archive writer](https://github.com/harbor-framework/harbor/blob/f507d64c702b793ce48b08ce11ab7c95d37b5fc3/src/harbor/publisher/publisher.py#L141-L164) and [TaskClient extraction procedure](https://github.com/harbor-framework/harbor/blob/f507d64c702b793ce48b08ce11ab7c95d37b5fc3/src/harbor/tasks/client.py#L469-L474). Each directory beside `dataset.toml` contains exactly the unpacked task. Its Harbor digest covers the packaged paths and bytes. The [dataset digest](https://github.com/harbor-framework/harbor/blob/f507d64c702b793ce48b08ce11ab7c95d37b5fc3/src/harbor/models/dataset/manifest.py#L249-L267) also binds `definitions.json`, which records the full task source digest and executable paths from the checkout. A recipe edit can therefore change the dataset digest while preserving the Harbor task digest.

Run `--check` against the approved export with the same task list in the same order. It repeats the archive round trip and compares all files and executable flags, including the checkout commitments. A mismatch requires the matching installation or a separately reviewed export. A campaign freeze separately records the evaluator build and prepared data.

Review selected directories before exporting. Keep inputs, study IDs, submissions and mutable run state outside them. Both commands run offline. Registry access, distribution rights and deployment qualification remain separate checks.
