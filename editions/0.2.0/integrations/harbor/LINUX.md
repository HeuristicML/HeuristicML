# ML Classics 0.2.0 on Linux

**All six tasks produced the same submitted source, predictions and metrics through both entry points.** We ran a [fixed program](fixed.py) directly and in a fresh Harbor job against each frozen 0.2.0 dataset. The timed model comparison used the direct controller. These short checks used no model service and have no campaign eligibility.

| Task | Fixed behavior | Direct and Harbor | Test size |
|---|---|---:|---:|
| IWSLT14 | Learn word counts at aligned positions | 12.17206 BLEU | 6,750 segments |
| SEVIR | Repeat the last frame | 0.25729 CSI-M | 256 events |
| Flickr8k | Give every candidate the same score | 0.53333% mean recall | 6,000 queries |
| Libri2Mix | Return the mixture on both channels | 0.000 dB SI-SDRi | 3,000 mixtures |
| VOC 2007 | Submit empty class files | 0.000% mAP | 4,952 images |
| enwik8 | Use gzip at level 1 | 3.381258 bits per byte | 100,000,000 bytes |

Flickr8k breaks ties by candidate order. The same tied predictions scored 0.51667% on the 0.1.0 gallery. The new hidden image and caption orders changed that score. Both paths used the same gallery within each version. The two zero grades above are valid measurements.

The [pairing test](parity.py) checks the selected source, checkpoints, prediction files, native metrics and Harbor reward. The [exact results](paired.json) include hashes and separate timing measurements. Wall time and CPU time cover the submitted program. Judge time is reported separately. Setup and input verification take additional time.

We used Linux x86-64, Python 3.12.16 on the host, Docker 29.7.2 and Harbor 0.32.0. All six packages passed `harbor lint`. All nine [adapter tests](test_adapter.py) passed with the prepared translation fixture enabled. In the recovery test a scripted client completed a two-turn preflight and paused after the second development turn. A new Harbor job resumed the same attempt at turn 3. Only the final selection reached the judge. The test simulated usage and charges.

[Run a paired check](README.md#verify-the-integration)
