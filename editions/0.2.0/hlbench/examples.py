"""Inspect recorded examples against a local copy of the original dataset."""
import argparse
import json
from pathlib import Path
import textwrap

from .box import sha


def read(p):
    return json.loads(p.read_text())


def plot():
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams.update({"text.parse_math": False, "figure.dpi": 140,
                                "text.color": "#142d43", "axes.titlecolor": "#142d43"})
    from matplotlib import pyplot as plt
    return plt


def vision(root, row):
    from PIL import Image
    captions = read(root/"test/captions.json")
    plt = plot()
    def photo(ax, i, label):
        ax.imshow(Image.open(root/f"test/images/{i:04}.png"))
        ax.set_title(label, fontsize=10)
        ax.axis("off")
    if row["direction"] == "i2t":
        fig, (left,right) = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
        photo(left, row["query"], "Query image")
        right.axis("off")
        for y, label, idx in [(0.82,"Top prediction",row["top5"][0]), (0.38,"First reference",row["gold"][0])]:
            right.text(0, y, label, weight="bold", color="#007666")
            right.text(0, y-.06, textwrap.fill(captions[idx], 58), va="top")
        title = "Image to caption"
    else:
        fig, axs = plt.subplots(1, 4, figsize=(12, 4), layout="constrained")
        for j, i in enumerate(row["top5"][:3]):
            photo(axs[j], i, "Rank " + str(j+1))
        photo(axs[-1], row["gold"][0], "Reference")
        title = textwrap.fill(captions[row["query"]], 94)
    fig.suptitle(title+f"\nFirst correct rank   {row['first_gold_rank']}", weight="bold", fontsize=12)
    return fig


def detection(root, row):
    from PIL import Image
    from matplotlib.patches import Rectangle
    plt = plot()
    fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")
    ax.imshow(Image.open(root/"test"/(row["id"]+".jpg")))
    for label, color, obj in [("Prediction","#ffbd24",row),("Matched reference","#13ede7",row["gold"])]:
        if obj:
            x, y, x2, y2 = obj["box"]
            ax.add_patch(Rectangle((x-1.5,y-1.5), x2-x+1,y2-y+1,fill=False,
                                   ec=color,lw=2,label=label))
    ax.legend(loc="upper center", bbox_to_anchor=(.5,-.01), ncol=2, frameon=False)
    ax.set_title(f"{row['class']}    /    {row['outcome'].replace('_',' ')}    /    IoU {row['iou']:.3f}")
    ax.axis("off")
    return fig


def rain(root, row, run, control):
    import numpy as np
    from matplotlib.colors import ListedColormap, BoundaryNorm
    plt = plot()
    name = row["id"]
    rows = [("History", root/"test/input"/name, [0, 6, 9, 12])]
    if control:
        rows.append(("Control", control/"predictions"/name, [0, 2, 5, 11]))
    rows.extend([("Forecast", run/"predictions"/name, [0, 2, 5, 11]),
                 ("Observed", root/"private"/name, [0, 2, 5, 11])])
    colors = ListedColormap(["#f0f4f7","#b1d8ed","#418ac6","#2b4c8c","#ffca4e","#e06436","#91204f"])
    bins = [0,16,74,133,160,181,219,256]
    norm = BoundaryNorm(bins, colors.N)
    fig, axs = plt.subplots(len(rows), 4, figsize=(9, .95+2.1*len(rows)), layout="constrained")
    for j, (label, path, indices) in enumerate(rows):
        x = np.load(path, allow_pickle=False)
        for ax, k in zip(axs[j], indices):
            im = ax.imshow(x[k], cmap=colors, norm=norm, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if j < 2:
                lead = (k-12 if j == 0 else k+1)*5
                ax.set_title(f"{lead:+d} min" if lead else "Now", fontsize=10)
        axs[j,0].set_ylabel(label, fontweight="bold", color="#142d43", fontsize=10)
    fig.suptitle("SEVIR     /     "+name.removesuffix(".npy"), fontsize=12, fontweight="bold")
    fig.colorbar(im, ax=axs, location="bottom", ticks=bins[:-1], shrink=.65,
                 aspect=45, label="Encoded VIL at the six CSI thresholds")
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True, help="Scored output directory")
    p.add_argument("--index", type=int, default=0, help="Zero-based index in examples.json")
    p.add_argument("--data", type=Path, help="Matching prepared data root")
    p.add_argument("--png", type=Path, help="Save a local plot for vision, detection or rain")
    p.add_argument("--control", type=Path, help="Optional second scored directory for rain")
    a = p.parse_args()
    receipt = read(a.run/"run.json")
    task = receipt["task"]
    rows = read(a.run/"examples.json")
    if isinstance(rows, dict):
        rows = [rows]
    if not 0 <= a.index < len(rows):
        p.error(f"Choose an index in [0, {len(rows)})")
    row = rows[a.index]
    if a.data:
        if sha(a.data/"manifest.json") != receipt["manifest_sha256"]:
            p.error("Use the exact data manifest for this run, including private permutations")
        if task == "translation":
            for k, name in (("source","test/source.de"),("reference","private/reference.en")):
                row[k] = (a.data/name).read_text().splitlines()[row["reference_line"]-1]
    print(json.dumps(row, indent=2, ensure_ascii=False))
    if a.png:
        if not a.data or task not in ("vision","detection","rain"):
            p.error("Plots require local data and a scored detection, vision or rain run")
        if a.control and read(a.control/"run.json")["manifest_sha256"] != receipt["manifest_sha256"]:
            p.error("Control and prediction data differ")
        if task == "rain":
            fig = rain(a.data, row, a.run, a.control)
        else:
            fig = {"vision":vision, "detection":detection}[task](a.data, row)
        fig.savefig(a.png, bbox_inches="tight")
