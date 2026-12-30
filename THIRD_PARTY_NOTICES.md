# Third-party notices

The [Apache License 2.0](LICENSE) applies to project-owned code. Third-party materials retain their own licenses. [Data sources and conditions](DATA.md) covers the six datasets, the separate COCO diagnostic, attribution for speech recordings and handling of examples.

## Speech scoring and preparation

Keep the two MIT license files with the speech adapter. They contain the complete copyright notices, permissions, conditions and warranty disclaimers.

| Material | Source and use | Notice |
|---|---|---|
| [`module_si_sdr.py`](tasks/speech/module_si_sdr.py) | Unmodified `pb_bss_eval/evaluation/module_si_sdr.py` from the [pb-bss-eval 0.0.2 wheel](https://pypi.org/project/pb-bss-eval/0.0.2/#files). The speech judge uses this function for both speaker assignments. | [MIT](tasks/speech/LICENSE.pb_bss_eval) · Copyright (c) 2019 Communications Engineering Group, Paderborn University |
| LibriMix | The [preparation code](tasks/speech/prepare.py) uses the clean mixture recipe and downloads the pairing and gain metadata from [LibriMix at `b898ca3`](https://github.com/JorisCos/LibriMix/tree/b898ca375c03e4039cdb3dbe3dd485aad58ec7d1). The independent audit fetches the original generator separately. | [MIT](tasks/speech/LICENSE.LibriMix) · Copyright (c) 2020 JorisCos |

To check the vendored scorer, compare it to the unpacked wheel. The SHA-256 of `module_si_sdr.py` is `1c56fa4a9222993853f2b3e186e6ab28e9d26b3179c6f1283a251f1dde1888bd`. The [LibriSpeech license](https://creativecommons.org/licenses/by/4.0/) applies separately to the audio.

## Software obtained separately

The source distribution includes recipes and wrappers. The following tools are installed, downloaded or supplied by the operator for the relevant task.

| Task | Upstream software |
|---|---|
| Translation | The split follows [fairseq's IWSLT14 recipe](https://github.com/facebookresearch/fairseq/blob/3d262bb25690e4eb2e7d3c1309b1e9c406ca4b99/examples/translation/prepare-iwslt14.sh). Preparation downloads pinned [Moses scripts and prefix files](https://github.com/moses-smt/mosesdecoder/tree/08e782040189e0abb3b43a4ec9245e6179e39eca/scripts). The Perl scripts specify [LGPL 2.1 or later](https://github.com/moses-smt/mosesdecoder/blob/08e782040189e0abb3b43a4ec9245e6179e39eca/COPYING). The judge uses [SacreBLEU 2.5.1](https://pypi.org/project/sacrebleu/2.5.1/). |
| Radar | The optional metric check and neural controls use [Earthformer](https://github.com/amazon-science/earth-forecasting-transformer/tree/7732b03bdb366110563516c3502315deab4c2026) under its [Apache 2.0 license](https://github.com/amazon-science/earth-forecasting-transformer/blob/7732b03bdb366110563516c3502315deab4c2026/LICENSE). |
| Retrieval | An optional audit compares ranks against [the original visual-semantic embedding evaluator](https://github.com/ryankiros/visual-semantic-embedding/blob/cfc391648ab530832b65ce68e4c291795b7c6071/evaluation.py) under its [Apache 2.0 license](https://github.com/ryankiros/visual-semantic-embedding/blob/cfc391648ab530832b65ce68e4c291795b7c6071/LICENSE). |
| Detection | The optional parity check retrieves the [Oxford VOC2007 development kit](https://www.robots.ox.ac.uk/~vgg/projects/pascal/VOC/voc2007/) and runs the original evaluator locally. |
| Compression | The baseline calls [XZ Utils](https://tukaani.org/xz/). A separate PPMd reference calls `7z`. See [7-Zip's distribution terms](https://www.7-zip.org/license.txt) for its components. |

The [Dockerfile](Dockerfile) and [package lock](requirements.lock) identify the build inputs. If distributing a built image or dependency cache, review the licenses, notices and source availability obligations for the actual operating system packages, libraries and binaries included in that artifact.

Some speech programs, including [this archived launcher](evidence/pilot/speech-01/solution/run.sh), link the separately installed single-precision FFTW library at replay. The repository includes source and build commands. It ships no linked executable or FFTW binary. FFTW is distributed under the GNU GPL, with separate licensing available from MIT. Consult [the project's license FAQ](https://www.fftw.org/faq/section1.html#isfftwfree) before distributing a linked program.

Some detectors link [OpenBLAS](https://github.com/OpenMathLib/OpenBLAS/blob/develop/LICENSE) from the installed Linux wheels at build time. The [timed detector](trials/astra-detection-1/solution/build.sh) expects the SciPy layout, while the [earlier detector](evidence/pilot/detection-01/solution/bu) expects the NumPy layout. Preserve the wheel versions, paths and [BLAS interface](https://docs.scipy.org/doc/scipy/building/blas_lapack.html). The translation programs also rely on standard build tools, including [make](trials/astra-translation-1/solution/run.sh), [xargs and an OpenMP-enabled C++ compiler](evidence/pilot/translation-01/solution/run.sh). These tools come from the execution environment.

## Agent-written programs

Model names identify the authoring systems. They imply no endorsement. Provider terms address rights between the provider and its customer. Generated code can still include material subject to another license. Keep any applicable source notices and returned attribution information when sharing programs. Review additions before distribution, including source embedded in build scripts. Record provenance alongside a frozen submission so its bytes and digest remain reproducible.

For direct API use, consult the [OpenAI Services Agreement, section 4](https://openai.com/policies/services-agreement/) and [Service Terms on code generation](https://openai.com/policies/service-terms/), [Anthropic Commercial Terms, sections B and D](https://www.anthropic.com/legal/commercial-terms), and [Google APIs Terms, section 5](https://developers.google.com/terms) together with the [Gemini API terms on generated content](https://aistudio.google.com/docs/terms#use-generated). Other gateways and account agreements can have different terms.
