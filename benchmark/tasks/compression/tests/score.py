"""Judge one isolated encode/decode pair. Never run a contestant's code here."""
import argparse
import hashlib
import json
from pathlib import Path
import stat

from hlbench.prediction import InvalidPredictionError, scoring

CANONICAL_SHA256 = "2b49720ec4d78c3c9fabaee6e4179a5e997302b3a70029f30f2d582218c024a8"
BYTES = 100_000_000
CHUNK = 1 << 20


def regular_size(path):
    st = path.lstat()
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"Expected regular file at {path.name}")
    return st.st_size


def count_submission(solution):
    if not solution.is_dir() or solution.is_symlink():
        raise ValueError("Missing frozen solution directory")
    total = 0
    for item in solution.iterdir():
        if stat.S_ISDIR(item.lstat().st_mode):
            total += count_submission(item)
        else:
            total += regular_size(item)
    return total


def evaluate(original, pred, solution, expected_bytes, expected_digest):
    archive, restored = pred / "archive", pred / "restored"
    if set(pred.iterdir()) != {archive, restored}:
        raise InvalidPredictionError("Expected exactly archive and restored")
    compressed = regular_size(archive)
    if compressed == 0:
        raise InvalidPredictionError("Empty archive")
    if regular_size(original) != expected_bytes:
        raise ValueError("Unexpected input file length")
    if regular_size(restored) != expected_bytes:
        raise InvalidPredictionError("Unexpected restored file length")
    digest = hashlib.sha256()
    offset = 0
    with original.open("rb") as src, restored.open("rb") as dst:
        while gold := src.read(CHUNK):
            actual = dst.read(len(gold))
            if gold != actual:
                i = next((i for i, (a, b) in enumerate(zip(gold, actual)) if a != b), len(actual))
                raise InvalidPredictionError(f"Round trip failed at byte offset {offset + i}")
            digest.update(gold)
            offset += len(gold)
        if dst.read(1) or offset != expected_bytes or digest.hexdigest() != expected_digest:
            raise ValueError("Corpus integrity or EOF check failed")
    submission_bytes = count_submission(solution)
    rate = 8 * (compressed + submission_bytes) / expected_bytes
    metrics = {
        "score": rate, "metric": "bits_per_byte_with_submission", "n": 1,
        "input_bytes": expected_bytes, "archive_bytes": compressed, "exact_match": True,
        "submission_bytes": submission_bytes,
        "bits_per_byte_with_submission": rate,
        "bits_per_byte": 8 * compressed / expected_bytes,
    }
    compressed_digest = hashlib.sha256()
    with archive.open("rb") as stream:
        prefix = stream.peek(32)[:32].hex()
        while block := stream.read(CHUNK):
            compressed_digest.update(block)
    examples = [{
        "id": "enwik8", "gold_sha256": expected_digest, "restored_sha256": digest.hexdigest(),
        "archive_sha256": compressed_digest.hexdigest(), "archive_prefix_hex": prefix,
        "bytes_compared": offset, "mismatches": 0,
    }]
    return metrics, examples


def score(root, pred, out, solution):
    if (root / "private" / "sha256").read_text().strip() != CANONICAL_SHA256:
        raise ValueError("Invalid reference checksum")
    metrics, examples = evaluate(root / "test" / "input", pred, solution, BYTES, CANONICAL_SHA256)
    out.mkdir(parents=True, exist_ok=True)
    for name, data in (("metrics", metrics), ("examples", examples)):
        (out / f"{name}.json").write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--pred", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--solution", type=Path, default=Path("/solution"))
    args = parser.parse_args()
    with scoring():
        score(args.root, args.pred, args.out, args.solution)
