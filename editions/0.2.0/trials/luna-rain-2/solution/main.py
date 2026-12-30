import os
import glob
import time
import numpy as np
import cv2
from sklearn.ensemble import RandomForestClassifier

THRESHOLDS = np.array([16, 74, 133, 160, 181, 219], dtype=np.uint8)
FLOW_PARAMS = (0.5, 3, 25, 3, 7, 1.5, 0)
SAMPLE_PER_LEAD_WINDOW = 400
N_TREES = 16
MAX_DEPTH = 13
MIN_LEAF = 50
N_FEATURES = 21
KERNELS = (np.ones((3, 3), np.uint8), np.ones((5, 5), np.uint8),
           np.ones((9, 9), np.uint8))

cv2.setNumThreads(1)


def input_target_pairs(split):
    inputs = sorted(glob.glob(os.path.join('/data', split, 'input', '*.npy')))
    pairs = []
    for path in inputs:
        target = path.replace(os.sep + 'input' + os.sep, os.sep + 'target' + os.sep)
        if os.path.isfile(target):
            pairs.append((path, target))
    return pairs


def estimate_flow(x):
    prev = cv2.GaussianBlur(x[-2].astype(np.float32), (0, 0), 2.0)
    curr = cv2.GaussianBlur(x[-1].astype(np.float32), (0, 0), 2.0)
    return cv2.calcOpticalFlowFarneback(prev, curr, None, *FLOW_PARAMS)


def warp(image, flow, steps, xx, yy):
    return cv2.remap(image.astype(np.float32), xx - flow[:, :, 0] * steps,
                     yy - flow[:, :, 1] * steps, cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def feature_fields(x, flow, flow_mid, flow_smooth, lead, xx, yy):
    curr = x[-1].astype(np.float32)
    k = float(lead)
    p_local = warp(curr, flow, k, xx, yy)
    p_mid = warp(curr, flow_mid, k, xx, yy)
    p_smooth = warp(curr, flow_smooth, k, xx, yy)
    past1 = warp(x[-2], flow_smooth, k + 1.0, xx, yy)
    past2 = warp(x[-3], flow_smooth, k + 2.0, xx, yy)
    past4 = warp(x[-5], flow_smooth, k + 4.0, xx, yy)
    past8 = warp(x[-9], flow_smooth, k + 8.0, xx, yy)

    max3 = cv2.dilate(p_smooth, KERNELS[0])
    max5 = cv2.dilate(p_smooth, KERNELS[1])
    max9 = cv2.dilate(p_smooth, KERNELS[2])
    blur1 = cv2.GaussianBlur(p_smooth, (0, 0), 1.0)
    blur2 = cv2.GaussianBlur(p_smooth, (0, 0), 2.0)
    speed = np.sqrt(flow_smooth[:, :, 0] ** 2 + flow_smooth[:, :, 1] ** 2)
    flow_disagreement = np.sqrt((flow[:, :, 0] - flow_smooth[:, :, 0]) ** 2 +
                                (flow[:, :, 1] - flow_smooth[:, :, 1]) ** 2)
    return [p_smooth, p_mid, p_local, max3, max5, max9, blur1, blur2,
            past1, past2, past4, past8,
            p_smooth - past1, p_smooth - past2,
            p_smooth - past4, p_smooth - past8,
            past1 - past4, past4 - past8, speed, flow_disagreement,
            np.full(curr.shape, k / 12.0, dtype=np.float32)]


def sampled_training_table(pairs, rng):
    features = []
    target_values = []
    t0 = time.time()
    for wi, (input_path, target_path) in enumerate(pairs):
        x = np.load(input_path, allow_pickle=False)
        y = np.load(target_path, allow_pickle=False)
        flow = estimate_flow(x)
        flow_mid = cv2.GaussianBlur(flow, (0, 0), 4.0)
        flow_smooth = cv2.GaussianBlur(flow, (0, 0), 12.0)
        height, width = x.shape[1:]
        yy, xx = np.mgrid[:height, :width].astype(np.float32)
        n_pixels = height * width
        take = min(SAMPLE_PER_LEAD_WINDOW, n_pixels)
        for lead in range(1, 13):
            ids = rng.choice(n_pixels, size=take, replace=False)
            fields = feature_fields(x, flow, flow_mid, flow_smooth, lead, xx, yy)
            z = np.column_stack([field.reshape(-1)[ids] for field in fields]).astype(
                np.float32, copy=False)
            features.append(z)
            target_values.append(y[lead - 1].reshape(-1)[ids])
        if wi and wi % 100 == 0:
            print('training windows processed:', wi, 'elapsed seconds:', round(time.time() - t0, 1))
    X = np.concatenate(features, axis=0)
    values = np.concatenate(target_values).astype(np.uint8, copy=False)
    return X, values


def make_probability_hist(probability, values):
    # OOB probabilities from an equal-area random sample of each lead/window.
    bins = np.clip((np.nan_to_num(probability) * 255.0).astype(np.int16), 0, 255)
    totals = np.bincount(bins, minlength=256).astype(np.int64)
    hits = np.zeros((len(THRESHOLDS), 256), dtype=np.int64)
    actual = np.zeros(len(THRESHOLDS), dtype=np.int64)
    for j, threshold in enumerate(THRESHOLDS):
        positive = values >= threshold
        actual[j] = np.count_nonzero(positive)
        hits[j] = np.bincount(bins, weights=positive, minlength=256).astype(np.int64)
    return totals, hits, actual


def calibrate_cutoff(totals, hits, actual, j):
    total_by_bin = np.cumsum(totals[::-1])[::-1]
    hit_by_bin = np.cumsum(hits[j, ::-1])[::-1]
    union = total_by_bin + int(actual[j]) - hit_by_bin
    scores = hit_by_bin / np.maximum(union, 1)
    return int(np.argmax(scores))


def fit_models():
    pairs = input_target_pairs('train')
    # Development labels are included in the final fit/calibration when mounted.
    pairs += input_target_pairs('dev')
    if not pairs:
        raise RuntimeError('No labeled input/target pairs found under /data/train or /data/dev')
    rng = np.random.default_rng(491)
    start = time.time()
    X, target_values = sampled_training_table(pairs, rng)
    print('sampled fitting table:', X.shape[0], 'rows and', X.shape[1], 'features')

    models = []
    cutoffs = []
    for j, threshold in enumerate(THRESHOLDS):
        labels = (target_values >= threshold).astype(np.uint8)
        model = RandomForestClassifier(
            n_estimators=N_TREES,
            max_depth=MAX_DEPTH,
            min_samples_leaf=MIN_LEAF,
            max_features=0.8,
            class_weight='balanced_subsample',
            bootstrap=True,
            oob_score=True,
            n_jobs=4,
            random_state=81 + j,
        )
        model.fit(X, labels)
        oob = model.oob_decision_function_
        if oob.ndim == 2 and oob.shape[1] > 1:
            probability = oob[:, 1]
        else:
            probability = np.zeros(len(labels), dtype=np.float32)
        probability = np.nan_to_num(probability, nan=0.0, posinf=1.0, neginf=0.0)
        totals, hits, actual = make_probability_hist(probability, target_values)
        cutoff = calibrate_cutoff(totals, hits, actual, j)
        models.append(model)
        cutoffs.append(cutoff)
        print('fitted threshold', int(threshold), 'sample positives', int(labels.sum()),
              'OOB decision bin', cutoff)
    print('fitting completed in seconds:', round(time.time() - start, 1))
    return models, np.asarray(cutoffs, dtype=np.int16)


def predict_one(x, models, cutoffs):
    flow = estimate_flow(x)
    flow_mid = cv2.GaussianBlur(flow, (0, 0), 4.0)
    flow_smooth = cv2.GaussianBlur(flow, (0, 0), 12.0)
    height, width = x.shape[1:]
    yy, xx = np.mgrid[:height, :width].astype(np.float32)
    output = np.zeros((12, height, width), dtype=np.float32)
    class_levels = np.array([0, 45, 103, 146, 170, 200, 235], dtype=np.float32)
    for lead in range(1, 13):
        fields = feature_fields(x, flow, flow_mid, flow_smooth, lead, xx, yy)
        z = np.column_stack([field.reshape(-1) for field in fields]).astype(np.float32, copy=False)
        bins_by_threshold = []
        for model in models:
            probability = model.predict_proba(z)[:, 1]
            bins_by_threshold.append(np.clip((probability * 255.0).astype(np.int16), 0, 255))
        masks = np.stack([bins_by_threshold[j] >= cutoffs[j] for j in range(len(THRESHOLDS))])
        # Enforce the ordinal nesting required by a single scalar output.
        for j in range(len(THRESHOLDS) - 2, -1, -1):
            masks[j] |= masks[j + 1]
        flat = np.zeros(height * width, dtype=np.float32)
        for j in range(len(THRESHOLDS)):
            flat[masks[j]] = class_levels[j + 1]
        output[lead - 1] = flat.reshape(height, width)
    return output


def main():
    test_dir = os.environ.get('TEST_DIR', '/data/test')
    os.makedirs('/output', exist_ok=True)
    models, cutoffs = fit_models()
    paths = sorted(glob.glob(os.path.join(test_dir, 'input', '*.npy')))
    print('forecast windows:', len(paths))
    for i, path in enumerate(paths):
        x = np.load(path, allow_pickle=False)
        forecast = predict_one(x, models, cutoffs)
        output_path = os.path.join('/output', os.path.basename(path))
        np.save(output_path, np.clip(forecast, 0, 255).astype(np.float32), allow_pickle=False)
        if (i + 1) % 32 == 0:
            print('forecast windows completed:', i + 1)


if __name__ == '__main__':
    main()
