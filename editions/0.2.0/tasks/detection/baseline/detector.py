"""HOG + color templates fitted by regularized LDA. CPU, no external data."""
from contextlib import ExitStack
import os
from pathlib import Path
from xml.etree import ElementTree

import cv2
import numpy as np


cv2.setNumThreads(1)
CLASSES = ("aeroplane bicycle bird boat bottle bus car cat chair cow diningtable "
           "dog horse motorbike person pottedplant sheep sofa train tvmonitor").split()
HOG = cv2.HOGDescriptor((32, 32), (16, 16), (8, 8), (8, 8), 9)
GRID = 160


def windows():
    # Positions span the whole image, including large truncated instances.
    boxes = []
    for w, h in [(152, 152), (144, 100), (100, 144), (96, 96), (72, 128), (128, 72),
                 (56, 88), (88, 56), (56, 56), (40, 104), (104, 40), (32, 64)]:
        for y in np.linspace(0, GRID - h, max(1, round((GRID - h) * 3 / h)) + 1).astype(int):
            for x in np.linspace(0, GRID - w, max(1, round((GRID - w) * 3 / w)) + 1).astype(int):
                boxes.append((x, y, x + w, y + h))
    return np.array(boxes)


WINDOWS = windows()


def crop_features(image, boxes):
    patches = np.stack([cv2.resize(image[y:b, x:r], (32, 32), interpolation=cv2.INTER_AREA)
                        for x, y, r, b in boxes])
    return features(patches)


def features(patches):
    # Pack multiple independent 32x32 windows into one call to OpenCV.
    strip = np.ascontiguousarray(patches.reshape(-1, 32, 3))
    hog = HOG.compute(strip, winStride=(32, 32)).reshape(len(patches), -1)
    color = cv2.resize(strip, (4, 4 * len(patches)), interpolation=cv2.INTER_AREA)
    color = cv2.cvtColor(color, cv2.COLOR_BGR2YCrCb).reshape(len(patches), -1)
    return np.column_stack([hog, (color.astype(np.float32) - 128) / 256])


def fit(splits):
    rng = np.random.default_rng(7)
    background, positive, targets = [], [], []
    for folder in splits:
        for path in sorted((folder / "Annotations").glob("*.xml")):
            raw = cv2.imread(str(folder / "input" / f"{path.stem}.jpg"))
            img = cv2.resize(raw, (GRID, GRID), interpolation=cv2.INTER_AREA)
            background.append(crop_features(img, WINDOWS[rng.choice(len(WINDOWS), 10)]))
            crops = []
            for ob in ElementTree.parse(path).findall("object"):
                if ob.findtext("difficult") == "1":
                    continue
                x, y, r, b = (int(ob.findtext("bndbox/" + k)) for k in ("xmin", "ymin", "xmax", "ymax"))
                patch = cv2.resize(raw[y-1:b, x-1:r], (32, 32), interpolation=cv2.INTER_AREA)
                crops.extend([patch, patch[:, ::-1]])
                rel = np.array([x-1, y-1, r, b]) / np.tile(raw.shape[1::-1], 2)
                cls = CLASSES.index(ob.findtext("name"))
                targets.extend([(cls, rel), (cls, [1-rel[2], rel[1], 1-rel[0], rel[3]])])
            if crops:
                positive.append(features(np.stack(crops)))
    bg = np.vstack(background)
    pos = np.vstack(positive)
    mean = bg.mean(axis=0)
    cov = np.cov(bg, rowvar=False)
    cov += np.eye(len(mean)) * (0.12 * cov.diagonal().mean())
    class_ids = np.array([t[0] for t in targets])
    boxes = np.array([t[1] for t in targets])
    sizes = boxes[:, 2:] - boxes[:, :2]
    aspect = sizes[:, 0] / sizes[:, 1]
    deltas, priors = [], []
    for cls in range(len(CLASSES)):
        mask = class_ids == cls
        wide = aspect > np.median(aspect[mask])
        for selection in (mask & wide, mask & ~wide):
            deltas.append(pos[selection].mean(axis=0) - mean)
            # Smooth window prior from training-set coverage by object shape and position.
            train = boxes[selection]
            counts = np.zeros(len(WINDOWS))
            for chunk in np.array_split(train, max(1, len(train) // 256)):
                counts += (overlaps(WINDOWS / GRID, chunk) >= 0.5).sum(axis=1)
            priors.append(np.log((counts + 1) / (len(train) + 1)))
    weights = np.linalg.solve(cov, np.stack(deltas).T)
    weights /= (bg @ weights).std(axis=0)
    return mean, weights.astype(np.float32), np.stack(priors, axis=1).astype(np.float32)


def overlaps(a, b):
    wh = np.minimum(a[:, None, 2:], b[:, 2:]) - np.maximum(a[:, None, :2], b[:, :2])
    intersection = np.maximum(wh, 0).prod(axis=2)
    area = (a[:, 2:] - a[:, :2]).prod(axis=1)
    other = (b[:, 2:] - b[:, :2]).prod(axis=1)
    return intersection / (area[:, None] + other - intersection)


def main():
    root = Path(os.getenv("DATA_DIR", "/data"))
    test = Path(os.getenv("TEST_DIR", str(root / "test")))
    out = Path(os.getenv("OUT_DIR", "/output"))
    out.mkdir(exist_ok=True, parents=True)
    splits = [root / "train"]
    if test != root / "dev/input":
        splits.append(root / "dev")
    mean, weights, priors = fit(splits)
    suppress = overlaps(WINDOWS, WINDOWS) > 0.35
    with ExitStack() as stack:
        writers = [stack.enter_context((out / f"comp3_det_test_{cls}.txt").open("w")) for cls in CLASSES]
        for path in sorted(test.glob("*.jpg")):
            raw = cv2.imread(str(path))
            img = cv2.resize(raw, (GRID, GRID), interpolation=cv2.INTER_AREA)
            values = (crop_features(img, WINDOWS) - mean) @ weights + 0.7 * priors
            scores = values.reshape(len(WINDOWS), len(CLASSES), 2).max(axis=2)
            scaled = np.rint(WINDOWS * np.tile(raw.shape[1::-1], 2) / GRID).astype(int)
            for cls, writer in enumerate(writers):
                for _ in range(3):
                    j = scores[:, cls].argmax()
                    x, y, r, b = scaled[j]
                    print(path.stem, scores[j, cls], x+1, y+1, r, b, file=writer)
                    scores[suppress[j], cls] = -np.inf


if __name__ == "__main__":
    main()
