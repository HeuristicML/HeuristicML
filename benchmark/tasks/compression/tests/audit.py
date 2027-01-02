from hlbench.audit import count, number, require
from hlbench.suite import RULES


def check_data(root, manifest, files):
    require(
        files["manifest.json"]
        in ["e29f9f925427a25dba40f535cddf776d8137f45d6c10e23e505608496639ae32"],
        "Unexpected pilot manifest",
    )
    pinned = {s + "/input": manifest[s]["sha256"] for s in ("dev", "test")}
    require(all(files[k] == v for k, v in pinned.items()), "Changed corpus bytes")
    require(
        (root / "private/sha256").read_text().strip() == pinned["test/input"],
        "Invalid corpus checksum",
    )
    return set(pinned) | {"private/sha256"}


def check_grade(m):
    require(
        m["exact_match"] is True
        and count(m["input_bytes"]) == 100_000_000
        and count(m["archive_bytes"]) > 0
        and count(m["submission_bytes"]) <= RULES["max_submission_bytes"],
        "Invalid enwik8 round trip",
    )
    # Both rates come from integer byte counts with a single division.
    # Require exact equality even for expanded archives and large parameter files.
    computed = 8 * (m["archive_bytes"] + m["submission_bytes"]) / m["input_bytes"]
    require(
        number(m["bits_per_byte"]) == 8 * m["archive_bytes"] / m["input_bytes"]
        and number(m["bits_per_byte_with_submission"]) == m["score"] == computed,
        "Inconsistent enwik8 rates",
    )


def valid_predictions(phase, files):
    return set(files) == ({"archive"} if phase == "encode" else {"restored"})


def check_artifact(directory, encoded):
    """Use identical rules for the private archive and the collected copy."""
    from hlbench import submission

    archive = directory / "archive"
    if encoded["status"] == "ok":
        require(
            archive.is_file()
            and not archive.is_symlink()
            and archive.stat().st_nlink == 1
            and archive.stat().st_size == count(encoded["length"])
            and submission.sha(archive)
            == encoded["archive_sha256"]
            == encoded["predictions"]["archive"],
            "Corrupt sealed archive",
        )
    else:
        require(
            not archive.exists()
            and not archive.is_symlink()
            and "length" not in encoded
            and "archive_sha256" not in encoded,
            "Unexpected archive",
        )


PREDECESSOR = "encode"


def transfer(directory, destination):
    import shutil

    shutil.copyfile(directory / "archive", destination / "archive")


def check_evidence(folder, encoded, grade):
    require(
        encoded["ended"] <= grade["started"] and encoded["host"] != grade["host"],
        "Broken encode/decode lineage",
    )
    if grade["status"] == "scored":
        metrics = grade["metrics"]
        require(
            metrics["archive_bytes"] == encoded["length"]
            and metrics["submission_bytes"]
            == sum(p.stat().st_size for p in (folder / "program").rglob("*") if p.is_file())
            and grade["predictions"]
            == {"restored": "2b49720ec4d78c3c9fabaee6e4179a5e997302b3a70029f30f2d582218c024a8"},
            "Wrong codec accounting",
        )
