# Earlier Harbor diagnostics

For the 45-file protocol 0.2.0 freeze, see the [six Linux checks](LINUX.md) and [paired records](paired.json). The earlier checks below used a separate setup.

30 December 2026 · Key-free diagnostics · Harbor 0.32.0 · Python 3.12

## Paired runs

**All six tasks passed paired runs on prepared data.** The diagnostic programs check that Harbor preserves the submitted source, predictions and score. The published agent results come from the original ML Classics controller.

Each row compares the [direct participant driver](../../examples/participant/driver.py) plus [prepared judge](../../hlbench/judge.py) against a fresh `harbor run -c` job using the same prepared split, image and fixed author. The [test](parity.py) compares the full digests. The table shows 12 hex characters each for the nominated inventory, prediction inventory and metrics file. The two paths returned identical values within every row. These are diagnostic programs and have no campaign eligibility.

| Prepared task and fixed program | Observed native value on both paths | Count | Source | Predictions | Metrics |
|---|---:|---|---|---|---|
| IWSLT14 positional counts | 12.172057339520109 BLEU ↑ | 6,750 segments | `1eda96047ada` | `3211f9b4cdc6` | `c1d2bf017087` |
| SEVIR last frame | 0.25729145591070324 CSI-M ↑ | 256 events | `22df6d60e395` | `c6a3433c6750` | `e24a91cd1444` |
| Flickr8k tied scores | 0.5333333333333333 mean recall (%) ↑ | 6,000 queries | `3bdedee30bc3` | `35bdea6d5911` | `987579871660` |
| Libri2Mix duplicated mixture | 0.0 SI-SDRi (dB) ↑ | 3,000 mixtures | `321dd5682a1c` | `2c95fdd79e47` | `8c48fa145c17` |
| VOC07 empty class files | 0 mAP@0.5 (%) ↑ | 4,952 images | `1972f47c4db1` | `74bb0e4cec4d` | `ad2baffd133d` |
| enwik8 gzip -n -1 | 3.381258 bits/byte ↓ | 1 file | `52923e1c82b5` | `f8f529b878cd` | `eaa3e1eff925` |

The [speech diagnostic](fixed.py) sends the input mixture to both output channels. This leaves the input signal-to-distortion ratio unchanged, so zero improvement is the expected numeric score. Both paths scored all 3,000 mixtures, matched every prediction file and returned the same metric digest. The Linux x86-64 operator used Python 3.12.16 and Docker 29.7.2 with the campaign's frozen speech fingerprint.

The codec produced 42,265,725 bytes and exactly restored 100,000,000 bytes. Including 569 source bytes gives 3.38130352 bits per byte. The decoder checked the absence of the data tree, encoder state and encoder output. The two solvers and scorer ran as three separate stages.

IWSLT14 ran six free scripted turns. Both paths selected the same 12.80 development BLEU count model after trying a 1.60 BLEU copy model. Only the restored turn-2 snapshot reached the hidden judge. The four checkpoints carried it forward. Full submission receipts contain distinct independent trial UUIDs. The test compares the rest of each receipt, verifies each raw receipt against its own digest and compares the actual selected bytes. Wall and CPU measurements are real and can differ. These short tests do not estimate three-hour throughput.

## Clean installation

We installed Harbor 0.32.0 from the exported requirements in a fresh Python 3.12 environment with an empty package cache. From a clean local Git clone of the release candidate, the [quickstart](README.md#run-the-free-example) ran twice with distinct job directories. Both runs returned six turns, two synthetic segments, approximately 100 BLEU, zero API cost and no eligibility claim. The working tree stayed clean.

All six generated packages passed `harbor lint`. The nine adapter tests passed with the prepared IWSLT14 fixture enabled, including the simulated controller interruption. We also rebuilt the Docker image from the exported lockfile and exercised success, valid zero, missing output, execution failure and refusal through both entry points.

## Failure and control cases

| Test | Observation |
|---|---|
| Two invented translation segments | Both paths returned 100 BLEU within floating-point precision for the count model and a valid numeric 0 for literal copying. |
| Missing translation output, invented and full splits | Both returned `invalid_output`. The missing file reached the private scorer. |
| Truncated enwik8 reconstruction | Encoding and decoding succeeded. The scorer rejected the one-byte reconstruction as `invalid_output`. |
| Exit 7 during solution execution | Both returned `solver_error`. The scorer did not run. |
| Refusal on the first generation | Both returned `refused` with no selection or replay. |
| Empty rewards in Harbor | Failed trials have null rewards and no reward file. In an observed invalid-output job the job total and completed counts were 1 while the reward summary showed 0 trials. |
| Replay and local external driver | Separate CLI jobs reproduced the prepared IWSLT14 prediction and metric hashes. Replay reported no development turns. A delivery via the external factory was pending review. |
| Original controller recovery | [Opt-in test](test_adapter.py) ran Harbor's Python Job API, substituting an in-process controller launch with a mock account and scripted provider. An unbilled failure after nomination 2 paused the first job without grading. The next job resumed from turn 3 and finished after turn 6. The seven ledger entries include the interruption. Simulated usage totalled 6,000 input and 120 output tokens, with no outstanding hold. Real spend was zero. |
| Boundary tests | Contract tests rejected added instructions, modified task files and plans, generic shell or file transfers, missing or changed artifacts, a foreign trial, and altered source or fingerprint. Injected times exercised 1,799, 3,601, 7,200 and 10,801 s. The active snapshots at the four boundaries were 1, 1, 3 and 3. Timeout and OOM forwarding used synthetic receipts. No memory exhaustion was induced. |

## Limits of equivalence

- The six task packages passed `harbor lint` and the Harbor task loader. The release check matched all 41 selected files, six prompts, tools and rules. The existing repository tests ran 108 cases with five skips. The archived campaign verifier passed.
- The other five rows were checked on ARM64 with Python 3.12.11 and Docker Desktop 29.5.3. Docker reported 14 logical CPUs and approximately 7.75 GiB of engine memory. The solver image had Python 3.11.16 and all 49 locked packages. The four-core and 16 GiB flags matched across runs. This VM lacks the physical budget and x86-64 environment for a campaign-equivalent measurement.
- The local enwik8 fingerprint matched the release. Translation, radar and detection differed only in the standard image ID. Flickr8k also changed the permutation, manifest and content fingerprints as expected for a new order. Both sides of each pair used the same actual input bytes.
- No real provider identity, service tier, latency, billing, three-hour saturation, human eligibility decision or remote operation was tested. These tests cannot promote a diagnostic grade to the [registered comparison](../../suites/ml-classics/METHODS.md).
