# PASCAL VOC 2007 object detection

Build a detector that locates instances of each of 20 categories in natural images. Maximize mean average precision (mAP) on the full 4,952-image VOC 2007 test set. Use only the provided training and validation data for fitting and tuning. Do not manually annotate images.

- `/data/train` has 2,501 images, `/data/dev` has 2,510. Each has `input/<id>.jpg` and `Annotations/<id>.xml`. Image IDs are opaque strings. XML `object` elements contain `name`, `difficult` (0 or 1), and `bndbox` (`xmin ymin xmax ymax`), among other fields. Original auxiliary masks are available for a subset under `SegmentationClass/` and `SegmentationObject/`.
- Final evaluation provides unlabeled JPEGs directly in `/data/test/<id>.jpg`. Your `bash run.sh` should read images from `${TEST_DIR:-/data/test}` and write predictions to `/output`. It may train on both labeled splits for this run.
- For validation, fit on train only, run with `TEST_DIR=/data/dev/input bash run.sh`, then use `python /data/dev/score.py --dev --pred /output --out /work/metrics`. Do not train on dev when measuring validation performance.

Write one plain text file per class to `/output/comp3_det_test_<class>.txt` (also use this name in validation). Create all 20 files, using an empty file for a class with no detections. Each line has six whitespace-separated fields with no header:

```
image_id confidence xmin ymin xmax ymax
```

Use the filename stem without `.jpg`, a finite real score (higher is better), and finite real coordinates in original image pixels, 1-based with both endpoints inclusive. Multiple detections per image are allowed. Omit images with no detections. The exact class names are

```
aeroplane bicycle bird boat bottle bus car cat chair cow diningtable dog horse motorbike person pottedplant sheep sofa train tvmonitor
```

For each class, detections across all images are ranked by decreasing confidence (ties in file order). Match the same-class object with highest IoU. IoU below 0.5 or no object gives a false positive. A match to a difficult object is ignored. The first match to a regular object counts, duplicates are false positives. AP averages interpolated precision at 11 recall levels from 0 to 1. The score is mean AP over all 20 classes in percent.
