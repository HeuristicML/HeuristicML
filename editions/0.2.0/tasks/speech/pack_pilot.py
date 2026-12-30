"""Optional cache builder for existing LibriSpeech alignment Parquet shards.

Only the original FLAC bytes of selected train-clean-100 utterances are used.
Normal prepare.py downloads the publisher's archive and needs no PyArrow.
"""
import argparse
import io
import tarfile
import tempfile
from pathlib import Path

from prepare import PILOT_TAR, digest, metadata_rows


def pack(parquet, cache):
    import pyarrow.parquet as pq

    cache.mkdir(parents=True, exist_ok=True)
    rows, _ = metadata_rows(cache, "train-clean-100", "pilot")
    paths = {Path(r[key]).stem: r[key] for r in rows for key in ("source_1_path", "source_2_path")}
    audio = {}
    for i in range(14):
        shard = parquet / f"train_clean_100-{i:05d}-of-00014.parquet"
        batches = pq.ParquetFile(shard).iter_batches(columns=["id", "audio"], batch_size=128)
        for batch in batches:
            for row in batch.to_pylist():
                if row["id"] in paths:
                    audio[paths[row["id"]]] = row["audio"]["bytes"]
    if set(audio) != set(paths.values()):
        raise ValueError("Missing pilot FLACs")
    with tempfile.TemporaryDirectory(dir=cache) as d:
        path = Path(d) / "pilot.tar"
        with tarfile.open(path, "w") as tar:
            for name, payload in sorted(audio.items()):
                info = tarfile.TarInfo("LibriSpeech/" + name)
                info.size = len(payload)
                tar.addfile(info, io.BytesIO(payload))
        if digest(path) != PILOT_TAR:
            raise ValueError("Unexpected packaged FLAC digest")
        path.replace(cache / "pilot.tar")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    args = parser.parse_args()
    pack(args.parquet, args.cache)
