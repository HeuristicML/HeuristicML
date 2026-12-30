# Six paired checks on Linux

We ran the [fixed diagnostic author](fixed.py) directly and through a fresh Harbor job for each of the six prepared tasks. The two paths used the same task fingerprint as the timed comparison. **All six pairs matched** on the selected source, predictions, grade and full metrics file. We used Linux x86-64, Python 3.12.16 for the host, Docker 29.7.2 and Harbor 0.32.0. All six packages passed `harbor lint`. The nine adapter tests included the scripted provider recovery test.

[Exact results and hashes](paired.json) · [How to run a pair](README.md#verify-the-integration)

| Task | Fixed behavior | Direct and Harbor | Test size |
|---|---|---:|---:|
| IWSLT14 | Positional counts | 12.17206 BLEU | 6,750 segments |
| SEVIR | Repeat the last frame | 0.25729 CSI-M | 256 events |
| Flickr8k | Tie all candidates | 0.51667% mean recall | 6,000 queries |
| Libri2Mix | Duplicate the mixture | 0.000 dB SI-SDRi | 3,000 mixtures |
| VOC 2007 | Empty detections | 0.000% mAP | 4,952 images |
| enwik8 | gzip at level 1 | 3.381258 bits per byte | 100,000,000 bytes |


The rows compare fixed programs on identical data. They do not measure any model. Use the same gallery permutation for both Flickr8k runs.
