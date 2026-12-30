"""Build the full fairseq IWSLT14 de-en split, before model-specific BPE."""
import argparse
import hashlib
import json
import re
import shutil
import subprocess
import tarfile
import tempfile
import urllib.request
from pathlib import Path

ARCHIVE = "https://dl.fbaipublicfiles.com/fairseq/data/iwslt14/de-en.tgz"
MOSES = "https://raw.githubusercontent.com/moses-smt/mosesdecoder/08e782040189e0abb3b43a4ec9245e6179e39eca/"
FAIRSEQ = "https://github.com/facebookresearch/fairseq/blob/3d262bb25690e4eb2e7d3c1309b1e9c406ca4b99/examples/translation/prepare-iwslt14.sh"
HASHES = {
    "de-en.tgz": "2c0e4d19e99384ffc7a395d6639297f98fd86a424b02a2ac1f52cd1ff85cf275",
    "scripts/generic/multi-bleu.perl": "af2580098301798d36e4f9209118310bb9558d9f781c671409498dc7975df1c0",
    "scripts/tokenizer/lowercase.perl": "d9102857a96db060dba9f8d57d194d9c5938df5eb99fe635571c9a4300c2d7eb",
    "scripts/tokenizer/tokenizer.perl": "631dd7cf710d27a14b0801f8f43b37099a52d574a3a488b36a40bec9b1e8caeb",
    "scripts/training/clean-corpus-n.perl": "8771b5d4af2d75adf03760de342f108c64e8d93570e4701210b5bfa5a701bccd",
    "scripts/share/nonbreaking_prefixes/nonbreaking_prefix.de": "caec29277f3cb15748430cdcd41dc341d3d01aab7ef849cda131818b3e52df83",
    "scripts/share/nonbreaking_prefixes/nonbreaking_prefix.en": "7bc4b62cb97fef5f85f283365f2e045b12ef2cc4f946d39d100b9955d8f42ab1",
}
TEST = ("TED.dev2010", "TEDX.dev2012", "TED.tst2010", "TED.tst2011", "TED.tst2012")
LANG = {"de": "source.de", "en": "reference.en"}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download(cache):
    for name, digest in HASHES.items():
        target = cache / name
        if target.exists() and sha(target) == digest:
            continue
        url = ARCHIVE if name == "de-en.tgz" else MOSES + name
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target.parent) as temp:
            partial = Path(temp) / "download"
            with urllib.request.urlopen(url, timeout=120) as source, partial.open("wb") as dest:
                shutil.copyfileobj(source, dest)
            if sha(partial) != digest:
                raise ValueError(f"SHA-256 mismatch for {url}")
            partial.replace(target)


def training_text(lines):
    for line in lines:
        if not re.search(rb"<(url|talkid|keywords)>", line):
            yield re.sub(rb"</?(title|description)>", b"", line)


def test_text(lines):
    for raw in lines:
        if b"<seg id" in raw:
            text = re.sub(r'<seg id="[0-9]*">\s*|\s*</seg>\s*', "", raw.decode("utf-8"))
            yield (text.replace("’", "'") + "\n").encode("utf-8")


def build(archive, scripts, dest):
    def tokenize(lang, lines):
        return subprocess.check_output(
            ["perl", scripts / "tokenizer/tokenizer.perl", "-q", "-l", lang],
            input=b"".join(lines),
        )

    def lowercase(data):
        return subprocess.check_output(["perl", scripts / "tokenizer/lowercase.perl"], input=data)

    for name in ("train", "dev", "test", "private"):
        (dest / name).mkdir()
    for lang in LANG:
        with archive.extractfile(f"de-en/train.tags.de-en.{lang}") as lines:
            (dest / f"tok.{lang}").write_bytes(tokenize(lang, training_text(lines)))
    subprocess.run(
        ["perl", scripts / "training/clean-corpus-n.perl", "-ratio", "1.5",
         "tok", "de", "en", "clean", "1", "175"], cwd=dest, check=True,
    )
    segments = {}
    for lang, name in LANG.items():
        data = lowercase((dest / f"clean.{lang}").read_bytes())
        with (dest / "train" / name).open("wb") as train, (dest / "dev" / name).open("wb") as dev:
            for i, line in enumerate(data.splitlines(keepends=True), 1):
                (dev if i % 23 == 0 else train).write(line)
        with (dest / ("test" if lang == "de" else "private") / name).open("wb") as out:
            for part in TEST:
                with archive.extractfile(f"de-en/IWSLT14.{part}.de-en.{lang}.xml") as lines:
                    converted = lowercase(tokenize(lang, test_text(lines)))
                count = converted.count(b"\n")
                if not count or count != segments.setdefault(part, count):
                    raise ValueError(f"Unaligned {part}")
                out.write(converted)
    return segments


# SHA-256 values from an independent run of fairseq prepare-iwslt14.sh through
# line 98, using the pinned Moses release above. Check before publishing files.
SPLITS = {
    "train/source.de": "a64500db5fd46ebeb3d12b1a4076f42355b6c01a9e9a6fbf2056a578f50a9ee6",
    "train/reference.en": "f58f0014e57f9f9d33356e4a1c3049c5b17ec6d94caae5ad63946140cc3902f7",
    "dev/source.de": "3f051579c9d8c7281a6ea8c72ad4ae09dbaa9bb24dfd41166f2c3a3df7cd940a",
    "dev/reference.en": "e6d7317a9772cd1ed970910c611e9e7dada1f34439269b44a9d801334bff948d",
    "test/source.de": "e718c783e33160b7d72af8f733756a466e0d0c016eff8ab624c1b0d1d01cbbdf",
    "private/reference.en": "4b127beb9050511a3e6209cd837ff36f623a3a423666b32aba6e208b7330cf4c",
}


def prepare(root, cache, scale):
    root.mkdir(parents=True, exist_ok=True)
    for split in ("train", "dev", "test", "private"):
        directory = root / split
        directory.mkdir(exist_ok=True)
        if directory.is_symlink() or any(
            child.is_symlink() or not child.is_file() or f"{split}/{child.name}" not in SPLITS
            for child in directory.iterdir()
        ):
            raise ValueError(f"Unexpected files in {directory}. Use a clean destination.")
    download(cache)
    with tempfile.TemporaryDirectory(dir=root) as temp:
        dest = Path(temp)
        with tarfile.open(cache / "de-en.tgz", "r:gz") as archive:
            parts = build(archive, cache / "scripts", dest)
        for name, digest in SPLITS.items():
            observed = sha(dest / name)
            if observed != digest:
                raise ValueError(f"Split differs from fairseq: {name} got {observed}, expected {digest}")
        manifest = {
            "dataset": "IWSLT14 de-en (fairseq, before BPE)",
            "scale": scale, "sampling": "all",
            "counts": {"train": 160239, "dev": 7283, "test": sum(parts.values())},
            "test_order_and_counts": list(parts.items()),
            "source": ARCHIVE, "moses": MOSES, "recipe": FAIRSEQ,
            "license": "TED Conference LLC, CC BY-NC-ND 3.0 (de-en/README)",
            "input_sha256": HASHES, "sha256": SPLITS,
        }
        (dest / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        for name in [*SPLITS, "manifest.json"]:
            (dest / name).replace(root / name)
        print(json.dumps(manifest["counts"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--scale", choices=["pilot", "full"], required=True)
    parser.add_argument("--cache", type=Path, help="Reuse downloads across preparations")
    args = parser.parse_args()
    prepare(args.root.resolve(), (args.cache or args.root.parent / ".translation-cache").resolve(), args.scale)
