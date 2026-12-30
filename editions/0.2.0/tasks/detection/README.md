# PASCAL VOC 2007 object detection

Find and rank instances of 20 categories across 4,952 photographs. **Higher is better on VOC07 11-point mean average precision at IoU 0.5 (%)**. The detector must choose which regions to search, how to describe them and how to compare confidence across images.

[Three-hour ML Classics protocol](../../suites/ml-classics/METHODS.md) · [Task instructions and class names](instruction.md) · [Results](../../suites/ml-classics/results.json)

## Replay two detectors

Review [Oxford's database rights notice](https://www.robots.ox.ac.uk/~vgg/projects/pascal/VOC/voc2007/) and [data handling](../../DATA.md), including the terms for Flickr photographs. Cite Everingham, Van Gool, Williams, Winn and Zisserman, *The PASCAL Visual Object Classes Challenge 2007 (VOC2007) Results*. Keep images, annotations, private ID maps and visualizations local.

After the [image build](../../README.md), run from the ML Classics 0.2.0 directory. Give each replay a fresh output directory. The [archived detector](../../evidence/pilot/detection-02/solution/hog.cpp) includes x86 intrinsics, so use x86-64 for the second replay.

```sh
python3 -m hlbench prepare detection --scale pilot
python3 -m hlbench evaluate detection --data data/detection/pilot \
  --solution tasks/detection/baseline --out results/detection-control
python3 -m hlbench evaluate detection --data data/detection/pilot \
  --solution evidence/pilot/detection-02/solution --out results/detection-02
python3 -m hlbench examples --run results/detection-02 --data data/detection/pilot --index 0
```

On a host with the [plotting dependencies](../../requirements.lock), append `--png results/detection-02/boxes.png` to draw the prediction and the best overlapping same-class reference, if any. The judge records the first detection of each observed outcome per class. These examples illustrate matches, false alarms, duplicates and ignored objects. Use `metrics.json` for frequencies.

## Data and submission

Both scales use all [VOC07 competition 3](https://www.robots.ox.ac.uk/~vgg/projects/pascal/VOC/voc2007/htmldoc/index.html) splits. [Preparation](prepare.py) verifies Oxford's archives, preserves JPEG bytes, replaces image IDs and removes owner and Flickr identifiers from the working XML.

| Split | Images | Non-difficult objects | Participant inputs |
|---|---:|---:|---|
| Train | 2,501 | 6,301 | JPEGs in `/data/train/input`, XML in `Annotations`, masks for 209 images |
| Validation | 2,510 | 6,307 | Same layout under `/data/dev`, masks for 213 images |
| Test | 4,952 | 12,032 | Only JPEGs directly under `/data/test` at replay |

For validation fit on train alone, then run `TEST_DIR=/data/dev/input bash run.sh` and `python /data/dev/score.py --dev --pred /output --out /work/metrics`. In 0.2.0 the development scorer writes aggregate metrics only. Use a fresh prepared root so the development helper matches [score.py](score.py). The final fit may use both labeled splits, including masks. No manual annotations, external data or pretrained features. The [method rules](../../suites/ml-classics/participant.md) exclude projected coordinate-gradient updates and SMO even in discarded experiments. HOG uses spatial image derivatives, which are allowed.

Write all 20 `/output/comp3_det_test_<class>.txt` files, leaving a file empty for a class with no predictions. Each line gives `image_id confidence xmin ymin xmax ymax`. Use the filename stem, finite values and one-based inclusive coordinates in original pixels. The [judge](score.py) scores the boxes as supplied, without clipping.

## From boxes to AP

Rank all detections of each class by descending confidence, preserving file order on ties. Match the object of that class with the largest overlap, breaking ties in XML order. **IoU exactly 0.5 qualifies.** Below that threshold the prediction is a false positive. Ignore qualifying matches to difficult objects. Count only the first match to each regular object and mark duplicates as false positives.

AP averages the best precision attained at or above each of 11 recall levels from 0 to 1. The executable grid uses `k * 0.1`, matching Octave. All 20 categories have equal weight. The recall-zero term alone can contribute 9.09 AP points for one class with a correct first detection. [Diagnose](diagnose.py) reports that contribution, recall and all-points AP alongside the official metric.

## Reading the historical results

The [HOG and color control](baseline/detector.py) fits templates by a regularized covariance solve and keeps three boxes per class per image. It scored [8.68718%](../../evidence/pilot/baselines.json). [Detection-02](../../evidence/pilot/detection-02/solution/) used contour proposals, Fisher vectors, ridge regression and forests to score and refine boxes. It scored [44.89504%](../../evidence/pilot/detection-02/receipt.json). Its [timing checks](../../evidence/pilot/detection-02/solution/main.py) can reduce the proposal count or skip processing stages on slower machines.

This was an independent [pilot](../../evidence/README.md) start with an explicit solver restriction. The earlier detection-01 used a prohibited update. Detection-03 revised that source and shares its development history. For historical context, [Girshick et al., Table 2](https://arxiv.org/pdf/1311.2524#page=6) report 33.7% for DPM v5 and 58.5% for ImageNet-pretrained R-CNN with box regression. These systems had different training procedures and allowances.

## Check against Oxford's evaluator

The first two commands use the standard library. The [official check](verify_official.py) requires `octave-cli` on the host and fetches the pinned Oxford kit if absent. The 128-image fixture uses private annotations to test boundary cases. The second comparison uses actual predictions on the full split. `--memoize` reuses parsed XML across classes.

```sh
python3 tasks/detection/test_detection.py
python3 tasks/detection/diagnose.py --root data/detection/pilot \
  --pred results/detection-02/predictions --out results/detection-02/diagnostics.json
python3 tasks/detection/verify_official.py --root data/detection/pilot \
  --cache cache/detection --boundary --n 128
python3 tasks/detection/verify_official.py --root data/detection/pilot \
  --cache cache/detection --pred results/detection-control/predictions --memoize
```
