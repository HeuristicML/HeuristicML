# Flickr8k image and caption retrieval

Rank 5,000 caption instances for each of 1,000 photographs and rank the photographs for each caption. **Higher is better on mean recall (%)** across both directions at ranks 1, 5 and 10. The program may reason jointly about this fixed, unlabeled gallery. The score measures retrieval, with no caption generation or new-category test.

[Three-hour ML Classics protocol](../../suites/ml-classics/METHODS.md) · [Task instructions](instruction.md) · [Results](../../suites/ml-classics/results.json)

## Replay on one shared gallery

The [dataset authors](https://hockenmaier.cs.illinois.edu/Framing_Image_Description/KCCA.html) provide access for noncommercial research or education. Photographers retain rights. Review [Flickr terms, permissions and mirror access](../../DATA.md) and cite [Hodosh, Young and Hockenmaier (2013)](https://doi.org/10.1613/jair.3994). Keep images, captions, match keys and visualizations local.

Build the [quickstart image](../../README.md) and allow about 5 GB for archives and prepared data. From the ML Classics 0.2.0 directory, prepare once and use a fresh `--out` for each replay. Use x86-64 for the [archived program's compiler flags](../../evidence/pilot/vision-01/solution/run.sh).

To use authorized local archives, place `Flickr8k_Dataset.zip` and `Flickr8k_text.zip` in `cache/vision` and add `--offline`. Otherwise preparation fetches missing files from a [third-party mirror](https://github.com/jbrownlee/Datasets/releases/tag/Flickr8k).

```sh
python3 -m hlbench prepare vision --scale pilot
python3 -m hlbench evaluate vision --data data/vision/pilot \
  --solution tasks/vision/baseline --out results/vision-control
python3 -m hlbench evaluate vision --data data/vision/pilot \
  --solution evidence/pilot/vision-01/solution --out results/vision-01
python3 -m hlbench examples --run results/vision-01 --data data/vision/pilot --index 0
```

The example gives the top five candidates, correct indices and first correct rank. With the [plotting dependencies](../../requirements.lock) on the host, append `--png results/vision-01/retrieval.png` to see the image, first prediction and a reference. The viewer checks that the manifest matches the run.

**Use a fresh data root for a new campaign.** [Preparation](prepare.py) shuffles images and individual captions independently in each split. Reusing a root preserves the order. To reconstruct that order elsewhere, supply `--orders` with your original `private/orders.json`. This file reveals the matches. The historical permutation stays private. Fresh shuffles can change ties, fitting order and scores.

## The two directions

Both scales use all 6,000 training, 1,000 development and 1,000 test photographs with five original captions each. The images are full-resolution RGB PNGs decoded from the source JPEGs. Each labeled split has `input/images/`, `input/captions.json` and `owners.json` mapping caption indices to image indices. Rehearse with `TEST_DIR=/data/dev/input bash run.sh` and score against the development owners. Keep those labels out of the rehearsal fit. The final fit may use all 7,000 labeled images.

At replay, `/data/test` contains only `images/` and `captions.json`. Write `/output/scores.npy` as a finite float32 or float64 array of shape `(1000, 5000)`. Larger entries rank higher. Smaller shuffled candidate indices win ties.

| Direction | Queries | Candidates per query | Hit at K |
|---|---:|---:|---|
| Image → text (rows) | 1,000 | 5,000 | Any of the image's five captions appears in the first K |
| Text → image (columns) | 5,000 | 1,000 | The caption's image appears in the first K |

The [judge](score.py) gives equal weight to all six percentages despite different query counts. A first correct rank of six earns a hit only at 10. The test set has 4,993 distinct strings among 5,000 instances. Equal strings retain their own labels, and a plausible caption paired with another image can still miss.

## Reading the historical results

The [kernel ridge control](baseline/retrieve.py) predicts caption TF-IDF from color and HOG descriptors fitted on the training split. On this edition's [test gallery](../../suites/ml-classics/vision-control/metrics.json), it scored 11.75333%. Training and development orders match protocol 0.1.0. We reshuffled test images and captions privately for 0.2.0, then held both permutations fixed. The earlier protocol scored 11.73667%. The [retired pilot gallery](../../evidence/pilot/baselines.json) yielded the same rounded score as 0.2.0 under a different order. Gallery identity comes from the [permutation digest](../../suites/ml-classics/freeze.json).

[Vision-01](../../evidence/pilot/vision-01/solution/) used 7,000 labeled images, Fisher vectors, kernel CCA and a caption affinity graph. Its [49.74667%](../../evidence/pilot/vision-01/receipt.json) came from the [turn-limited pilot](../../evidence/README.md). Both programs use the unlabeled pool. The archived program also varies the features and ranking work with elapsed time.

The [gallery transfer check](../../evidence/diagnostics/transfer.json) held Flickr8k labels fixed and changed the gallery to 1,000 COCO images. Vision-01 scored 22.99% there. It had higher mean recall than vision-02 on Flickr8k, yet the first correct caption fell beyond rank 1,000 for 45 image queries versus four for vision-02. Inspect tail ranks alongside mean recall. For historical context, the six OxfordNet recalls in [Kiros et al., Table 1](https://arxiv.org/pdf/1411.2539#page=7) average 35.82% with pretrained visual features.

## Check the rankings

The [audit](audit.py) checks hashes, pixels and caption bindings against the [Stanford split](https://cs.stanford.edu/people/karpathy/deepimagesent/). It resolves ties before comparing recalls and median ranks with the [original VSE evaluator](https://github.com/ryankiros/visual-semantic-embedding/blob/cfc391648ab530832b65ce68e4c291795b7c6071/evaluation.py). [Compare](compare.py) resamples each image with its five caption queries 4,000 times, keeping the gallery fixed. Both prediction folders must use the same permutation.

```sh
curl -fL https://cs.stanford.edu/people/karpathy/deepimagesent/caption_datasets.zip \
  -o cache/vision/caption_datasets.zip
curl -fL https://raw.githubusercontent.com/ryankiros/visual-semantic-embedding/cfc391648ab530832b65ce68e4c291795b7c6071/evaluation.py \
  -o cache/vision/evaluation.py
docker run --rm --network none -e OPENBLAS_NUM_THREADS=2 \
  -v "$PWD/tasks/vision:/task:ro" -v "$PWD/data/vision/pilot:/data:ro" \
  -v "$PWD/cache/vision:/cache:ro" -v "$PWD/results:/runs:ro" hlbench:1 bash -ec '
    python /task/test_vision.py
    python /task/audit.py --root /data --cache /cache --karpathy /cache/caption_datasets.zip \
      --evaluation /cache/evaluation.py --pred /runs/vision-control/predictions
    python /task/compare.py --root /data --pred /runs/vision-01/predictions \
      --reference /runs/vision-control/predictions'
```
