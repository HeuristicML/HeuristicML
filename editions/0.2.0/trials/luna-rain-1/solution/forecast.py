"""Classical SEVIR nowcast: optical-flow transport plus shallow tree classifiers."""
import glob
import gc
import os
import cv2
import numpy as np
from sklearn.ensemble import RandomForestClassifier

HEIGHT = 384
WIDTH = 384
THRESHOLDS = np.array([16, 74, 133, 160, 181, 219], dtype=np.uint8)
OUTPUT_VALUES = np.array([5, 41, 92, 133, 160, 181, 219], dtype=np.uint8)
TREE_THRESHOLDS = (160, 181, 219)
TREE_PROB_CUTS = (0.727, 0.830, 0.903)
# Each first-three forecast is a calibrated scalar decision for its threshold.
PHYSICAL_CUTS = (17.75, 71.75, 125.25, 157.25, 184.25, 217.75)
PHYSICAL_CONFIG_INDEX = (0, 1, 2, 3, 4, 5)
CONFIGS = ((0.5, 2.4), (1.0, 3.2), (0.75, 3.2),
           (1.25, 3.2), (1.0, 1.2), (0.5, 1.2))
N_FEATURES = 14

YGRID, XGRID = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
EDGE_DISTANCE = (
    np.minimum(np.minimum(XGRID, WIDTH - 1 - XGRID),
               np.minimum(YGRID, HEIGHT - 1 - YGRID)) / 192.0
).astype(np.float32)
DILATE3 = np.ones((3, 3), dtype=np.uint8)
DILATE7 = np.ones((7, 7), dtype=np.uint8)


def make_features(x):
    """Build per-lead advected intensity/context features from one history."""
    x = np.asarray(x, dtype=np.uint8)
    if x.shape != (13, HEIGHT, WIDTH):
        raise ValueError("expected input shape (13,384,384)")
    current = x[-1].astype(np.float32)
    current_img = cv2.GaussianBlur(np.log1p(current) * 50.0, (0, 0), 1.2)

    previous = x[-2].astype(np.float32)
    image_previous = cv2.GaussianBlur(np.log1p(previous) * 50.0,
                                      (0, 0), 1.2)
    flow_one = cv2.calcOpticalFlowFarneback(
        current_img, image_previous, None, 0.5, 4, 25, 4, 7, 1.5, 0)
    older = x[-5].astype(np.float32)
    image_older = cv2.GaussianBlur(np.log1p(older) * 50.0, (0, 0), 1.2)
    flow_four = cv2.calcOpticalFlowFarneback(
        current_img, image_older, None, 0.5, 4, 25, 4, 7, 1.5, 0)

    # Farneback is used backward in time: this is the semi-Lagrangian
    # backtrace field for one five-minute step.
    velocity0 = 0.55 * flow_one + 0.45 * (flow_four / 4.0)
    old_at_current = cv2.remap(
        previous, XGRID + flow_one[:, :, 0], YGRID + flow_one[:, :, 1],
        cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    tendency = current - old_at_current
    speed = np.sqrt(np.sum(velocity0 * velocity0, axis=2)).astype(np.float32)
    flow_disagreement = np.sqrt(
        np.sum((flow_one - flow_four / 4.0) ** 2, axis=2)).astype(np.float32)

    fields = []
    for growth, blur in CONFIGS:
        source = np.maximum(current, current + growth * tendency)
        fields.append(cv2.GaussianBlur(source, (0, 0), blur))

    result = []
    velocity = velocity0.copy()
    adv_speed = speed.copy()
    adv_disagreement = flow_disagreement.copy()
    adv_tendency = tendency.copy()
    for lead in range(1, 13):
        map_x = XGRID + velocity[:, :, 0]
        map_y = YGRID + velocity[:, :, 1]
        fields = [cv2.remap(field, map_x, map_y, cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                  for field in fields]
        adv_speed = cv2.remap(adv_speed, map_x, map_y, cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        adv_disagreement = cv2.remap(
            adv_disagreement, map_x, map_y, cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        adv_tendency = cv2.remap(adv_tendency, map_x, map_y, cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=0)

        central = fields[2]
        local_max3 = cv2.dilate(central, DILATE3)
        local_max7 = cv2.dilate(central, DILATE7)
        local_mean = cv2.GaussianBlur(central, (0, 0), 1.0)
        lead_map = np.full((HEIGHT, WIDTH), float(lead), dtype=np.float32)
        result.append(np.stack(
            fields + [local_max3, local_max7, local_mean, adv_tendency,
                      adv_speed, adv_disagreement, lead_map, EDGE_DISTANCE],
            axis=2).astype(np.float32, copy=False))

        # Carry the motion field with the semi-Lagrangian trajectory.
        velocity = cv2.remap(velocity, map_x, map_y, cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return result


def train_forests():
    """Fit three impurity-split forests on balanced, stratified pixel samples."""
    input_files = glob.glob("/data/train/input/*.npy")
    if not input_files:
        return None
    input_files = [fn for fn in input_files
                   if os.path.isfile(fn.replace("/input/", "/target/"))]
    if not input_files:
        return None

    rngs = [np.random.default_rng(527 + j) for j in range(3)]
    x_parts = [[] for _ in TREE_THRESHOLDS]
    y_parts = [[] for _ in TREE_THRESHOLDS]
    for num, fn in enumerate(input_files):
        x = np.load(fn, allow_pickle=False)
        y = np.load(fn.replace("/input/", "/target/"), allow_pickle=False)
        feature_by_lead = make_features(x)
        for lead in range(12):
            f = feature_by_lead[lead].reshape(-1, N_FEATURES)
            largest_signal = np.max(f[:, :6], axis=1)
            target = y[lead].reshape(-1)
            for j, threshold in enumerate(TREE_THRESHOLDS):
                rng = rngs[j]
                positives = np.flatnonzero(target >= threshold)
                negatives = np.flatnonzero(target < threshold)
                keep_pos = min(64, len(positives))
                if len(positives) > keep_pos:
                    positives = rng.choice(positives, keep_pos, replace=False)

                hard = negatives[largest_signal[negatives] > max(1.0, 0.30 * threshold)]
                easy = negatives[largest_signal[negatives] <= max(1.0, 0.30 * threshold)]
                keep_hard = min(64, len(hard))
                keep_easy = min(64, len(easy))
                if len(hard) > keep_hard:
                    hard = rng.choice(hard, keep_hard, replace=False)
                if len(easy) > keep_easy:
                    easy = rng.choice(easy, keep_easy, replace=False)
                remaining = 128 - len(hard) - len(easy)
                if remaining > 0:
                    used = np.concatenate((hard, easy))
                    pool = np.setdiff1d(negatives, used, assume_unique=False)
                    fill = pool if len(pool) <= remaining else rng.choice(
                        pool, remaining, replace=False)
                    easy = np.concatenate((easy, fill))

                if len(positives):
                    x_parts[j].append(f[positives].copy())
                    y_parts[j].append(np.ones(len(positives), dtype=np.uint8))
                if len(hard) + len(easy):
                    inds = np.concatenate((hard, easy))
                    x_parts[j].append(f[inds].copy())
                    y_parts[j].append(np.zeros(len(inds), dtype=np.uint8))
        if (num + 1) % 100 == 0:
            print("sampled training windows", num + 1, flush=True)

    forests = []
    for j, threshold in enumerate(TREE_THRESHOLDS):
        train_x = np.concatenate(x_parts[j]).astype(np.float32, copy=False)
        train_y = np.concatenate(y_parts[j])
        x_parts[j] = None
        y_parts[j] = None
        model = RandomForestClassifier(
            n_estimators=24, max_depth=11, min_samples_leaf=80,
            max_features=7, bootstrap=True, max_samples=0.75,
            n_jobs=4, random_state=2025)
        model.fit(train_x, train_y)
        forests.append(model)
        del train_x, train_y
        gc.collect()
        print("fitted tree classifier for threshold", threshold, flush=True)
    return forests


def predict_one(x, forests):
    feature_by_lead = make_features(x)
    pred = np.zeros((12, HEIGHT, WIDTH), dtype=np.uint8)
    for lead, feature in enumerate(feature_by_lead):
        flat = feature.reshape(-1, N_FEATURES)
        mask0 = feature[:, :, 0] >= PHYSICAL_CUTS[0]
        mask1 = feature[:, :, 1] >= PHYSICAL_CUTS[1]
        mask2 = feature[:, :, 2] >= PHYSICAL_CUTS[2]
        masks = [mask0, mask1, mask2]
        if forests is not None:
            for model, cutoff in zip(forests, TREE_PROB_CUTS):
                probability = model.predict_proba(flat)[:, 1]
                masks.append(probability.reshape(HEIGHT, WIDTH) >= cutoff)
        else:
            masks.extend([
                feature[:, :, 3] >= PHYSICAL_CUTS[3],
                feature[:, :, 4] >= PHYSICAL_CUTS[4],
                feature[:, :, 5] >= PHYSICAL_CUTS[5]])
        # Setting levels in ascending order makes all threshold masks nested.
        frame = pred[lead]
        for value, mask in zip(OUTPUT_VALUES[1:], masks):
            frame[mask] = value
    return pred


def main():
    test_dir = os.environ.get("TEST_DIR", "/data/test")
    test_files = sorted(glob.glob(os.path.join(test_dir, "input", "*.npy")))
    os.makedirs("/output", exist_ok=True)
    for stale in glob.glob("/output/*.npy"):
        try:
            os.remove(stale)
        except OSError:
            pass
    forests = train_forests()
    for num, fn in enumerate(test_files):
        x = np.load(fn, allow_pickle=False)
        forecast = predict_one(x, forests)
        np.save(os.path.join("/output", os.path.basename(fn)), forecast,
                allow_pickle=False)
        if (num + 1) % 32 == 0:
            print("forecast windows", num + 1, flush=True)


if __name__ == "__main__":
    main()
