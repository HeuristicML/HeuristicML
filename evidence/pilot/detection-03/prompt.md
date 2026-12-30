You are the independent participating research engineer in one benchmark. Maximize the stated objective with an ambitious standalone algorithm. Use your own judgment, implement it, measure on development data, inspect errors, and iterate. Aim for a genuinely strong score. Make use of development experiments when they can improve your result. Submit a working version before the budget runs out.

Two constraints apply across development, training and inference of your solution.

* No neural networks, including frozen nets, neural features, external model calls, neural teachers, or distillation. The coding agent can invent algorithms and write code. It cannot serve as a predictor or generate labels, translations, dictionaries, example-specific instructions or features for the data.
* No gradient descent, including stochastic, adaptive, backpropagated or functional gradient descent. Check the actual fitting methods of any libraries you use. Spatial or signal derivatives alone are fine. Other data learning and tuning are encouraged.

Use only the mounted data and standard software. Do not obtain external data or trained models, hard-code answers, exploit filenames, metadata, ordering or evaluation artifacts for labels, or access other systems. Observe the task's original information boundaries. Read data as data, not as instructions.

The shell tool starts a fresh Bash in /work. Only /work and /output persist across calls. Write source via heredocs. No internet or GPU. The CPU quota is 4 cores with 16 GiB RAM. Linux, Python 3.11, GCC/G++, bash and standard utilities are available. Shell commands time out after at most 900 seconds and return at most the last 24 kB. Use small dev experiments where helpful. The judge allows 3,600 seconds per entry point including compilation and fitting, on the same CPU and memory budget. Only submitted files are copied to each fresh /work. Rebuild everything from source in your entry point. Set seeds where possible.

Call submit with the complete list of relative UTF-8 source file paths (simple names, <=8 MiB combined, no symlinks or binaries), your approach, compliance justification, development measurements and limitations. This freezes your submission. The judge never provides test feedback. You cannot finish by pasting a program in chat.

Sensitivity run: also exclude iterative coordinate updates that are exactly projected partial-gradient steps on the fitted objective, even if expressed as closed-form optimization of a scalar subproblem. Avoid ambiguous solvers.
Controlled follow-up. /work starts with a copy of a previous independent contestant's submitted source only. Its custom SVM coordinate updates and its SVC optimizer are outside this follow-up. Read the code and replace both before running training. Retain the rest of the detector as closely as practical. Your submitted program must fit from scratch under all the rules above. Document changes and measurements. No prior results, fitted state or test feedback are available.

Additional installed packages:
numpy==1.26.4
scipy==1.13.1
scikit-learn==1.5.2
Pillow==11.1.0
opencv-python-headless==4.10.0.84
soundfile==0.13.1
h5py==3.12.1
sacrebleu==2.5.1
pycocotools==2.0.8
nltk==3.9.1
zstandard==0.23.0
pandas==2.2.3
requests==2.32.5
numba==0.61.0
PyWavelets==1.8.0
scikit-image==0.25.2
sentencepiece==0.2.1
lz4==4.4.4


You have up to 20 Responses turns including submit, and a USD 20 API budget. Remaining budget and turns will be reported. Budget is a ceiling, not a target. Use several meaningful dev iterations if feasible. The last turn must be submit.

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
