import math

from hlbench.audit import count, require, same


def check_data(root, manifest, files):
    require(
        files["manifest.json"]
        in ["2509ce126455ffaaf5b59c6229b302587b1e4abe503eb075b97a3384dd9910e8"],
        "Unexpected pilot manifest",
    )
    pinned = manifest["sha256"]
    require(all(files[k] == v for k, v in pinned.items()), "Changed corpus bytes")
    return set(pinned)


def check_grade(m):
    require(
        m["signature"] == "nrefs:1|case:lc|eff:no|tok:none|smooth:none|version:2.5.1"
        and count(m["ref_len"]) == 131156
        and count(m["hyp_len"]) >= m["n"],
        "Wrong BLEU settings",
    )
    require(
        len(m["matched"]) == len(m["total"]) == 4 and m["total"][0] == m["hyp_len"],
        "Invalid BLEU order",
    )
    precisions = []
    for hit, total in zip(m["matched"], m["total"]):
        require(count(hit) <= count(total), "Invalid n-gram counts")
        precisions.append(hit / total if total else 0)
    bp = math.exp(min(0, 1 - m["ref_len"] / m["hyp_len"]))
    same(m["brevity_penalty"], bp)
    computed = 100 * bp * math.prod(precisions) ** 0.25
    same(m["score"], computed)


def valid_predictions(phase, files):
    return "predictions.en" in files
