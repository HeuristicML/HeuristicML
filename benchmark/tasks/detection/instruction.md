# PASCAL VOC 2007 object detection

Build a detector that locates instances of each of 20 categories in natural images. Maximize mean average precision (mAP) on the full 4,952-image VOC 2007 test set. Use only the provided training and validation data for fitting and tuning. Do not manually annotate images.

Each test image is one instance. You may consider all regions and objects in it together. Do not use other test images to choose boxes, normalize features or adjust confidences.

- `/data/train` has 2,501 images, `/data/dev` has 2,510. Each has `input/<id>.jpg` and `Annotations/<id>.xml`. Image IDs are opaque strings. XML `object` elements contain `name`, `difficult` (0 or 1), and `bndbox` (`xmin ymin xmax ymax`), among other fields. Original auxiliary masks are available for a subset under `SegmentationClass/` and `SegmentationObject/`.
- Final evaluation provides unlabeled JPEGs directly in `/data/test/<id>.jpg`. Your `bash run.sh` should read images from `${TEST_DIR:-/data/test}` and write predictions to `/output`. It may train on both labeled splits.
- To run on the labeled development images, use `TEST_DIR=/data/dev/input bash run.sh`. The corresponding annotations are in `/data/dev/Annotations`.

Write one plain text file per class to `/output/comp3_det_test_<class>.txt` (also use this name in validation). Create all 20 files, using an empty file for a class with no detections. Each line has six whitespace-separated fields with no header:

```
image_id confidence xmin ymin xmax ymax
```

Use the filename stem without `.jpg`, a finite real score (higher is better), and finite real coordinates in original image pixels, 1-based with both endpoints inclusive. Multiple detections per image are allowed. Omit images with no detections. The exact class names are

```
aeroplane bicycle bird boat bottle bus car cat chair cow diningtable dog horse motorbike person pottedplant sheep sofa train tvmonitor
```

For each class, the judge ranks detections across all images by decreasing confidence, breaking ties in file order. Match the same-class object in the image with highest IoU, breaking ties in XML order. Use inclusive boxes without clipping. IoU below 0.5 or no object gives a false positive. Ignore matches to difficult objects and exclude those objects from the recall denominator. The first match to a regular object counts, duplicates are false positives. At each of 11 recall levels (k × 0.1 for k from 0 to 10), take the highest precision attained at or above that recall, or zero if unreachable. AP averages those values. The score is mean AP over all 20 classes in percent.

Validation masks and boxes may be used for the fit. Do not use projected coordinate-gradient or SMO solvers in any experiment.

## Harbor submission

Start from scratch in /work. Write the complete standalone program, including source and fitted files, directly in /submission. Only that directory is collected. Test your entry points from there on development data before finishing. Inspect aggregate diagnostics only. Never print or transmit individual examples or labels. Use supplied data and installed tools only. No neural networks or gradient-based descent, including discarded experiments. Read /rules/methods-guide.md for the method boundaries. Submit at most 200 regular files and 4 GiB, with no links. Each entry runs offline for up to 3,600 seconds in a fresh copy with an empty /output.
