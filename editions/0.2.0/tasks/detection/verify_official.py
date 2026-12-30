"""Compare the Python scorer with Oxford's unmodified 2007 MATLAB evaluator."""
import argparse
import json
from pathlib import Path
import subprocess
import tarfile
from tempfile import TemporaryDirectory

from prepare import FILES, PREFIX, verified
from score import CLASSES, FILE, annotations, score

DEVKIT = ("VOCdevkit_08-Jun-2007.tar", "f4027a9768d6eef4a7eb958740ac9eda26f52dda2bbd1a8da9ae63083b7f89f8")


def boundary_fixture(labels, folder):
    """Judge-only differential test on real objects with exact 0.5 IoU and ties."""
    gold = annotations(labels)
    for cls in CLASSES:
        with (folder / FILE.format(cls)).open("w") as f:
            n = 0
            for i, (key, objects) in enumerate(gold.items()):
                if i % 13 == 0:
                    print(key, 8 - i % 4, 1, 1, 1, 1, file=f)
                for obj in objects:
                    if obj["name"] != cls:
                        continue
                    n += 1
                    x, y, r, b = obj["box"]
                    print(key, 9 - n % 6, x, y, x + (r - x + 1) / 2 - 1, b, file=f)
                    print(key, 2 - n % 3, x, y, r, b, file=f)


def compare(root, cache, pred, n, memoize):
    devkit = verified(cache, *DEVKIT)
    filename = "VOCtest_06-Nov-2007.tar"
    test = verified(cache, filename, FILES[filename])
    originals = json.loads((root / "private/original_ids.json").read_text())
    labels = root / "private/Annotations"
    ids = sorted(p.stem for p in labels.glob("*.xml"))
    if n:
        ids = ids[:n]
    with TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        for name in ("code", "prepared", "xml", "pred"):
            (scratch / name).mkdir()
        with tarfile.open(devkit) as src:
            for member in src:
                if member.name.startswith("VOCdevkit/VOCcode/") and member.name.endswith(".m"):
                    (scratch / "code" / Path(member.name).name).write_bytes(src.extractfile(member).read())
        with tarfile.open(test) as src:
            allowed = set(src.extractfile(PREFIX + "ImageSets/Main/test.txt").read().decode().split())
            if {originals[p.stem] for p in labels.glob("*.xml")} != allowed:
                raise ValueError("The XML set differs from the official test split")
            for key in ids:
                raw = src.extractfile(PREFIX + f"Annotations/{originals[key]}.xml").read()
                (scratch / "xml" / f"{key}.xml").write_bytes(raw)
                (scratch / "prepared" / f"{key}.xml").write_bytes((labels / f"{key}.xml").read_bytes())
        # VOCevaldet textread expects two columns, discarding column two.
        (scratch / "ids.txt").write_text("".join(f"{k} 0\n" for k in ids))
        if pred is None:
            boundary_fixture(scratch / "prepared", scratch / "pred")
        else:
            selected = set(ids)
            for cls in CLASSES:
                name = FILE.format(cls)
                with (pred / name).open() as src, (scratch / "pred" / name).open("w") as dst:
                    for line in src:
                        if line.strip() and line.split()[0] in selected:
                            dst.write(" ".join(line.split()) + "\n")
        ours = score(scratch / "prepared", scratch / "pred", scratch / "out")
        if memoize:
            # The stock dispatcher calls VOCreadrecxml on XML files. Reuse its
            # results across classes while checking that file order is unchanged.
            (scratch / "PASreadrecord.m").write_text("""
function record = PASreadrecord(path)
  persistent records paths i;
  if isempty(i)
    records = cell(1,COUNT);
    paths = cell(1,COUNT);
    i = 0;
  end
  i = mod(i,COUNT)+1;
  if isempty(records{i})
    paths{i} = path;
    records{i} = VOCreadrecxml(path);
  else
    assert(strcmp(path, paths{i}));
  end
  record = records{i};
end
""".replace("COUNT", str(len(ids))))
        (scratch / "official.m").write_text("""
warning('off', 'all');
addpath('code');
VOCinit;
VOCopts.testset = 'test';
VOCopts.imgsetpath = 'ids.txt';
VOCopts.annopath = 'xml/%s.xml';
VOCopts.detrespath = 'pred/%s_det_test_%s.txt';
f = fopen('aps.txt','w');
for k = 1:length(VOCopts.classes)
    cls = VOCopts.classes{k};
    [rec, prec, ap] = VOCevaldet(VOCopts,'comp3',cls,0);
    peak = max([0; prec(isfinite(prec))(:)]);
    fprintf(f,'%s %.17g %.17g\\n',cls,100*ap,100*peak/11);
    fflush(f);
end
fclose(f);
""")
        subprocess.run(["octave-cli", "-q", "official.m"], cwd=scratch, check=True)
        rows = [line.split() for line in (scratch / "aps.txt").read_text().splitlines()]
        diff = {cls: abs(float(ap) - ours["per_class"][cls]["ap"]) for cls, ap, _ in rows}
        zero_recall = sum(float(peak) for _, _, peak in rows) / len(CLASSES)
        if set(diff) != set(CLASSES) or not all(d <= 1e-9 for d in diff.values()):
            print(diff)
            raise ValueError("Python and VOCevaldet disagree")
        print(json.dumps(dict(n=len(ids), mAP=ours["score"], zero_recall_contribution=zero_recall,
                              max_delta=max(diff.values()), delta=diff)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("--root", "--cache"):
        parser.add_argument(arg, required=True, type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pred", type=Path, help="compare baseline or model output")
    mode.add_argument("--boundary", action="store_true", help="generate judge-only boundary cases")
    parser.add_argument("--n", type=int, default=0, help="limit to first N opaque IDs for a faster audit")
    parser.add_argument("--memoize", action="store_true", help="cache the parsed XML across classes")
    args = parser.parse_args()
    compare(args.root, args.cache, args.pred, args.n, args.memoize)
