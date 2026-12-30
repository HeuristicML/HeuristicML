"""Prepare clean, minimum-duration Libri2Mix from the published recipe."""
import argparse
import csv
import hashlib
import io
import json
import tarfile
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

REV = "b898ca375c03e4039cdb3dbe3dd485aad58ec7d1"
UPSTREAM = f"https://raw.githubusercontent.com/JorisCos/LibriMix/{REV}"
RECIPE = f"{UPSTREAM}/scripts/create_librimix_from_metadata.py"
# OpenSLR 12 MD5 and SHA-256 of the corresponding pinned LibriMix CSV.
SOURCES = {
    "test-clean": ("32fa31d27d2e1cad72775fee3f4849a9",
                   "e3d4dc64a03fbbb00ba807a821df2994dbc0c3a9c6fe6a176cfa14949bd8624e"),
    "dev-clean": ("42e2234ba48799c1f50f24a7926300a1",
                  "43ad88e65ee8678be73a79920fba1dcf44fa87271ba95a57205707edc0b85f77"),
    "train-clean-100": ("2a93770f6d5c6c964bc36631d331a522",
                        "4de1fdee085ed3f0149c42159d7774be427c8a48eeb2e4d6a92fc632022647d5"),
    "train-clean-360": ("c0e676e450a7ff2f54aeade5171606fa",
                        "9b2fb465aeee0c0506dd808d11a395f32b8f3ef18f75e7ee4d5c53f3eb0742fe"),
}
PILOT_SIZE = 2048
# Optional small cache of the original FLACs for exactly the pilot training pairs.
PILOT_TAR = "bb54c02e9269f66d11125e25008511108cde6e19d7c2d11b2a50595258a2b3f1"
PILOT_SOURCE = "https://huggingface.co/datasets/gilkeyio/librispeech-alignments/tree/0daa1eb43dda38ee6ce752e785555380e5628f5c/data"


def digest(path, algorithm="sha256"):
    h = hashlib.new(algorithm)
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(path, urls, checksum):
    algorithm = "md5" if len(checksum) == 32 else "sha256"
    if not path.exists():
        errors = []
        for url in urls:
            print(f"Fetching {url}", flush=True)
            part = None
            try:
                with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
                    part = Path(f.name)
                    with urllib.request.urlopen(url, timeout=90) as response:
                        for block in iter(lambda: response.read(1024 * 1024), b""):
                            f.write(block)
                if digest(part, algorithm) != checksum:
                    raise ValueError("wrong checksum")
                part.replace(path)
                return
            except (OSError, ValueError) as exc:
                errors.append(f"{url} {exc}")
            finally:
                if part is not None:
                    part.unlink(missing_ok=True)
        raise OSError(errors)
    if digest(path, algorithm) != checksum:
        raise ValueError(f"Corrupt cache file {path}")


def metadata_rows(cache, subset, scale):
    _, sha256 = SOURCES[subset]
    metadata = cache / f"libri2mix_{subset}.csv"
    url = f"{UPSTREAM}/metadata/Libri2Mix/{metadata.name}"
    fetch(metadata, [url], sha256)
    with metadata.open(newline="") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: hashlib.sha256(r["mixture_ID"].encode()).digest())
    pilot_train = scale == "pilot" and subset == "train-clean-100"
    if pilot_train:
        rows = rows[:PILOT_SIZE]
    return rows, url


def get_split(cache, subset, scale):
    md5, sha256 = SOURCES[subset]
    rows, url = metadata_rows(cache, subset, scale)
    pilot_train = scale == "pilot" and subset == "train-clean-100"
    if pilot_train and (cache / "pilot.tar").exists():
        archive = cache / "pilot.tar"
        fetch(archive, [], PILOT_TAR)
        source = {"flac_source": PILOT_SOURCE, "pilot_tar_sha256": PILOT_TAR}
    else:
        archive = cache / f"{subset}.tar.gz"
        urls = [f"https://{host}/resources/12/{archive.name}"
                for host in ("www.openslr.org", "openslr.elda.org", "openslr.trmal.net")]
        fetch(archive, urls, md5)
        source = {"flac_source": urls[0], "archive_md5": md5}
    source.update(metadata_url=url, metadata_sha256=sha256, num_pairs=len(rows))
    return archive, rows, source


def store_pair_groups(root, archive):
    """Only a same/different flag from the corpus metadata, kept in private."""
    with tarfile.open(archive, "r:gz") as tar:
        lines = tar.extractfile("LibriSpeech/SPEAKERS.TXT").read().decode().splitlines()
    categories = {}
    for line in lines:
        if line and not line.startswith(";"):
            speaker, sex, subset, *_ = map(str.strip, line.split("|"))
            if subset == "test-clean":
                categories[speaker] = sex
    groups = {}
    with (root / "private/ids.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            a, b = [categories[row[key].split("-")[0]] for key in ("s1", "s2")]
            groups[row["filename"]] = "same" if a == b else "different"
    (root / "private/pair_groups.json").write_text(json.dumps(groups, indent=2) + "\n")


def extract(archive, rows, scratch):
    needed = {f"LibriSpeech/{r[f'source_{i}_path']}" for r in rows for i in (1, 2)}
    with tarfile.open(archive, "r|*") as tar:
        for member in tar:
            if member.name in needed and member.isfile():
                (scratch / Path(member.name).name).write_bytes(tar.extractfile(member).read())
                needed.remove(member.name)
    if needed:
        raise ValueError(f"{len(needed)} missing utterances, including {min(needed)}")


def make_audio(row, scratch):
    # The upstream noise track is extended to at least the longer utterance.
    # It affects neither the minimum length nor mix_clean and can be omitted.
    sources = []
    for i in (1, 2):
        path = scratch / Path(row[f"source_{i}_path"]).name
        speech, rate = sf.read(path, dtype="float32")
        if rate != 16000 or speech.ndim != 1:
            raise ValueError(path)
        scaled = speech * np.float32(row[f"source_{i}_gain"])
        sources.append(resample_poly(scaled, 8000, rate))
    n = min(map(len, sources))
    a, b = (s[:n] for s in sources)
    return a + b, a, b


def render(root, split, rows, scratch, offset, hasher, ids):
    label = "private" if split == "test" else split
    destinations = (root / split / "input", root / label / "s1", root / label / "s2")
    for folder in destinations:
        folder.mkdir(parents=True, exist_ok=True)
    samples = 0
    for i, row in enumerate(rows, offset):
        name = f"{i:06d}.wav"
        ids.append([name, *row["mixture_ID"].split("_")])
        signals = make_audio(row, scratch)
        samples += len(signals[0])
        for directory, signal in zip(destinations, signals):
            wav = io.BytesIO()
            sf.write(wav, signal, 8000, format="WAV", subtype="PCM_16")
            payload = wav.getvalue()
            (directory / name).write_bytes(payload)
            hasher.update(payload)
    return samples


def prepare(root, cache, scale):
    cache.mkdir(parents=True, exist_ok=True)
    manifest = dict(task="speech", scale=scale, recipe=RECIPE, variant="Libri2Mix/wav8k/min/mix_clean",
                    license="LibriSpeech CC BY 4.0, LibriMix MIT", sources={}, splits={})
    speakers_seen = set()
    for split in ("test", "dev", "train"):
        subsets = [split + "-clean"] if split != "train" else ["train-clean-100"]
        if split == "train" and scale == "full":
            subsets.append("train-clean-360")
        ids, samples, h = [], 0, hashlib.sha256()
        for subset in subsets:
            archive, rows, source = get_split(cache, subset, scale)
            manifest["sources"][subset] = source
            print(f"{split}: {len(rows)} mixtures from {archive.name}", flush=True)
            with tempfile.TemporaryDirectory(dir=cache) as d:
                extract(archive, rows, Path(d))
                samples += render(root, split, rows, Path(d), len(ids), h, ids)
        folder = root / ("private" if split == "test" else split)
        with (folder / "ids.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["filename", "s1", "s2"])
            writer.writerows(ids)
        if split == "test":
            store_pair_groups(root, archive)
        speakers = {s.split("-")[0] for _, a, b in ids for s in (a, b)}
        if speakers & speakers_seen:
            raise ValueError("Speaker overlap")
        speakers_seen.update(speakers)
        for directory in (folder / "s1", folder / "s2", root / split / "input"):
            if len(list(directory.iterdir())) != len(ids):
                raise ValueError(f"Stale files in {directory}. Use separate dataset roots for each scale.")
        manifest["splits"][split] = dict(n=len(ids), samples=samples, speakers=len(speakers),
                                         unique_utterances=len({s for _, a, b in ids for s in (a, b)}),
                                         ids_sha256=digest(folder / "ids.csv"), wav_sha256=h.hexdigest())
        print(manifest["splits"][split], flush=True)
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--scale", choices=("pilot", "full"), required=True)
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()
    prepare(args.root, args.cache or args.root.parent / "cache", args.scale)
