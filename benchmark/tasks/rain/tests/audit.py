from hlbench.audit import count, number, require, same


def check_data(root, manifest, files):
    require(
        files["manifest.json"]
        in ["9cfc1f7761da12d1cd613ba05168de9cf29e1efd2d024133882d621d8547d8eb"],
        "Unexpected pilot manifest",
    )
    expected = set()
    for split, rows in manifest["splits"].items():
        labels = "private" if split == "test" else split + "/target"
        for row in rows:
            for folder, frames in ((split + "/input", 13), (labels, 12)):
                path = f"{folder}/{row['name']}"
                expected.add(path)
                # The pinned recipe emits contiguous uint8 arrays with a 128-byte header.
                require(
                    (root / path).stat().st_size == 128 + frames * 384 * 384,
                    "Invalid SEVIR file size",
                )
    return expected


def check_grade(m):
    require(
        m["split"] == "test"
        and m["scale"] == "pilot"
        and count(m["fold"]) == 0
        and m["events_sha256"]
        == "99981d56ba9d6bced56e8ca1689c507ec1fcb7d752523c21fd87ffdae3413439",
        "Wrong SEVIR cohort",
    )
    # Earthformer SEVIRSkillScore mode 0 pools the full lead axis before division.
    thresholds = (16, 74, 133, 160, 181, 219)
    counts = m["counts_by_threshold_lead_hmf"]
    require(len(counts) == len(thresholds), "Wrong threshold count")
    csi = []
    for threshold, leads in zip(thresholds, counts):
        require(
            len(leads) == 12
            and all(len(row) == 3 and sum(map(count, row)) <= 256 * 384 * 384 for row in leads),
            "Invalid radar counts",
        )
        hits, misses, false = map(sum, zip(*leads))
        csi.append(hits / (hits + misses + false + 0.0001))
        same(m["csi"][str(threshold)], csi[-1])
    same(number(m["mse"], 0, 1), number(m["sse_vil"], 0) / (255**2 * 256 * 12 * 384**2))
    computed = sum(csi) / 6
    same(m["score"], computed)


def valid_predictions(phase, files):
    import re

    return len(files) == 256 and all(re.fullmatch(r"[0-9a-f]{24}\.npy", path) for path in files)
