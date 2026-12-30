# Data for ML Classics

You can check the recorded results without downloading any datasets. To replay a program, prepare one task on a trusted host. **SEVIR is a good first run for a lab reviewing data permissions.** Its publisher lists no use restrictions. The [project license](LICENSE) covers project-owned code. Each dataset has its own terms, including when it comes from a public mirror.

## Dataset citations

| Dataset | What to cite |
|---|---|
| IWSLT14 German–English | Cettolo, Girardi and Federico (2012), [WIT³](https://aclanthology.org/2012.eamt-1.60/), for the TED transcripts and translations. Cettolo et al. (2014), [Report on the 11th IWSLT evaluation campaign](https://aclanthology.org/2014.iwslt-evaluation.1/). |
| SEVIR | Veillette, Samsi and Mattioli (2020), [SEVIR](https://proceedings.neurips.cc/paper/2020/hash/fa78a16157fed00d7a80515818432169-Abstract.html). Include the [data source and access date](#sevir--rain). |
| Flickr8k | Hodosh, Young and Hockenmaier (JAIR 2013), [Framing Image Description as a Ranking Task](https://doi.org/10.1613/jair.3994). |
| Libri2Mix | Cosentino et al. (2020), [LibriMix](https://arxiv.org/abs/2005.11262), for the mixtures and Panayotov et al. (2015), [LibriSpeech](https://www.danielpovey.com/files/2015_icassp_librispeech.pdf), for the recordings. |
| PASCAL VOC 2007 | Everingham, Van Gool, Williams, Winn and Zisserman (2007), [The PASCAL Visual Object Classes Challenge 2007 (VOC2007) Results](https://www.robots.ox.ac.uk/~vgg/projects/pascal/VOC/voc2007/workshop/index.html). |
| enwik8 | Matt Mahoney, [Large Text Compression Benchmark](https://mattmahoney.net/dc/text.html). The [test data](https://mattmahoney.net/dc/textdata.html) come from the 3 March 2006 English Wikipedia dump by Wikipedia contributors. |

## Prepare one task

After building the image in the [quickstart](README.md), run these commands from the ML Classics 0.2.0 directory. The second command demonstrates how to reuse the cache with networking disabled in the preparation container.

```sh
python3 -m hlbench prepare rain --scale pilot
python3 -m hlbench prepare rain --scale pilot --offline --root "$PWD/data/rain/recheck"
```

Use the task names below with `prepare`. The default cache is `cache/<task>`. The prepared root is `data/<task>/pilot` for the ML Classics split. Keep the source archives, notices, generated `manifest.json` and private mappings on the evaluator host. Checksums identify the data version. Review permission to use a mirror or redistribute its contents separately.

## Network and storage planning

Approximate transfer sizes below describe a cold pilot cache on 30 December 2026, excluding the Docker image, prepared arrays, workspaces and predictions. You can run the synthetic [submission example](examples/participant/README.md) without acquiring any of these datasets.

| Task | Download | What the trusted cache holds |
|---|---:|---|
| Translation | 20 MB plus scripts | `de-en.tgz` and the pinned Moses files under `scripts/` |
| Compression | 359 MB | Two ZIP archives or their verified raw inputs |
| Detection | 911 MB | The original trainval and test archives |
| Retrieval | 1.12 GB | Image and text ZIP files |
| Radar | 3.50 GB | Catalog and 480 VIL event ranges, cached in compressed form |
| Speech | 7.07 GB plus pairing tables | Test, dev and train-clean-100 archives and LibriMix CSVs |

Allow additional space for each concurrently active workspace. A cloud contest host and a laptop may have different network routes and CPU architectures. Run `python3 -m hlbench doctor` before preparing a full run.

If an upstream host times out, retain completed cache files. On another trusted machine with access to the same sources, run the preparation step with a dedicated `--cache` folder. Transfer the cache privately where permitted and use `--offline` with a fresh `--root` on the evaluator. The preparer checks the source digests. When a cache entry fails validation, compare it to the pinned source before replacing the affected file. Do not relax a hash check to accept a different version. Separate builds of the retrieval task should normally have different order hashes. Reuse the chosen prepared root across competitors.

## Sources and conditions

The links below identify the inputs and the upstream conditions. The handling recommendations are for this benchmark. Check whether your purpose, location and intended disclosures are covered by the license, another permission or an applicable exception.

### SEVIR · [rain](tasks/rain/README.md)

Storm EVent ImageRy (SEVIR) was accessed on 2026-12-29 from the [Registry of Open Data on AWS](https://registry.opendata.aws/sevir/). Record your own access date when citing a fresh download. The [preparer](tasks/rain/prepare.py) reads the catalog and selected NEXRAD VIL event ranges from the public S3 bucket. No AWS account is required. Keep test targets private for independent evaluation.

### IWSLT14 German to English · [translation](tasks/translation/README.md)

The `de-en/README` in the [fairseq-hosted archive](https://dl.fbaipublicfiles.com/fairseq/data/iwslt14/de-en.tgz) credits TED Conference LLC and identifies [CC BY-NC-ND 3.0](https://creativecommons.org/licenses/by-nc-nd/3.0/legalcode.en). It describes training and development in the IWSLT 2014 campaign. The [recipe](tasks/translation/prepare.py) tokenizes and lowercases the text locally. The license limits use to noncommercial purposes, allows certain necessary format changes and gives no general permission to make adaptations such as translations. Assess your basis for the processing and evaluation before running, including any commercial research. See also [TED's current usage policy](https://www.ted.com/about/our-organization/our-policies-terms/ted-talks-usage-policy).

Keep transcripts, references, processed text and sentence predictions local. Predictions can repeat protected passages. Share scores, token counts and line numbers for local inspection.

### Flickr8k · [vision](tasks/vision/README.md)

The [dataset authors](https://hockenmaier.cs.illinois.edu/Framing_Image_Description/KCCA.html) offer the data for noncommercial research or education and direct users to the [Flickr terms](https://www.flickr.com/help/terms). Photographers retain rights. Check individual image permissions, which can include [different Creative Commons licenses](https://www.flickr.com/creativecommons/).

The [preparer](tasks/vision/prepare.py) checks `Flickr8k_Dataset.zip` and `Flickr8k_text.zip`. It downloads missing archives from a [third-party mirror](https://github.com/jbrownlee/Datasets/releases/tag/Flickr8k). To use your own authorized copies, place both in the task cache and pass `--offline`. Keep images, captions and the new `private/orders.json` local. Reuse the same prepared root across participants in a comparison. An archived order reveals the old assignment.

### PASCAL VOC 2007 · [detection](tasks/detection/README.md)

Use Oxford's [VOC2007 release and database rights notice](https://www.robots.ox.ac.uk/~vgg/projects/pascal/VOC/voc2007/). The notice points to [Flickr terms](https://www.flickr.com/help/terms) for applicable photos. Consult the original annotations for contributor information. The [preparer](tasks/detection/prepare.py) strips owner and Flickr ID fields and replaces filenames in the working copy. This does not change image rights. Keep images, annotations, masks and original ID maps local.

### Libri2Mix · [speech](tasks/speech/README.md)

The [clean two-speaker recipe](tasks/speech/prepare.py) uses [LibriSpeech ASR corpus](https://www.openslr.org/12/) by Panayotov, Chen, Povey and Khudanpur under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The optional [alignment mirror](https://huggingface.co/datasets/gilkeyio/librispeech-alignments) lists the same license. Only the speech recordings are needed from that mirror. The pairing and gain tables come from [LibriMix](https://github.com/JorisCos/LibriMix/tree/b898ca375c03e4039cdb3dbe3dd485aad58ec7d1) under [MIT](tasks/speech/LICENSE.LibriMix). The clean task uses no WHAM! noise.

Audio changes include gain, resampling to 8 kHz, trimming, mixing and PCM encoding. Listening examples can also contain estimated separation and playback gain adjustments. If sharing permitted excerpts, credit the source, link the license, retain applicable notices and identify changes. Consider voice privacy separately. Keep speaker and utterance mappings and individual diagnostics local.

### enwik8 · [compression](tasks/compression/README.md)

The [Large Text Compression Benchmark](https://mattmahoney.net/dc/textdata.html) supplies bytes from the 3 March 2006 English Wikipedia XML dump by Wikipedia contributors. See the [GNU Free Documentation License](https://www.gnu.org/licenses/fdl-1.2.html) and [Wikimedia licensing history](https://meta.wikimedia.org/wiki/Licensing_update). The [recipe](tasks/compression/prepare.py) takes development bytes 200,000,000 through 209,999,999 of enwik9 and evaluates the entire enwik8 file. A lossless archive can recover the original text and contributor metadata. Share byte counts and digests. Keep the text, encoded archive and reconstruction local.

### Historical COCO gallery check

The optional retrieval diagnostic uses a separate gallery. The [COCO terms](https://cocodataset.org/#termsofuse) give the COCO Consortium's annotations a [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) license. The photographs remain subject to their own rights and Flickr terms. This gallery is outside the six-task comparison.

## Hosted agents and public results

**An offline shell can still return data to a hosted model.** A controller can forward stdout, stderr, tool errors and earlier conversation turns. Run computations on the mounted training and development files locally. Return aggregate statistics, code, synthetic fixtures and diagnostics free of record contents. For instance, report a length histogram and BLEU by length bucket. Keep raw examples, encoded copies, personal identifiers, private grades and credentials out of requests. Inspect the actual outbound path, including retry and resume logic. Prompt instructions alone cannot enforce that boundary. If you cannot authorize the transfer, use local evaluation or a local participant.

Check the service and account you use. A provider's training policy and its retention policy answer different questions. Stored conversations, safety logs and intermediaries can retain inputs. See [OpenAI API data controls](https://developers.openai.com/api/docs/guides/your-data), [Anthropic commercial terms](https://www.anthropic.com/legal/commercial-terms) and [retention](https://privacy.claude.com/en/articles/7996866-how-long-do-you-store-my-organization-s-data), and the [Gemini API paid and unpaid terms](https://aistudio.google.com/docs/terms) and [stored interactions](https://aistudio.google.com/docs/interactions#data-storage-retention).

Publish reviewed source, version identifiers, checksums, aggregate scores and resource summaries. Review generated examples, logs, submissions and figures separately for copied data, identifiers and third-party code. A results directory can contain original audio, predicted text or other recoverable content. See [third-party notices](THIRD_PARTY_NOTICES.md) before redistributing code.
