"""Only the encoder service sees the original handoff. The decoder gets bytes only."""

import os
import shutil
import sys
from pathlib import Path

from hlbench import submission
from hlbench.collect import DELIVERY, SEALED, handoff
from hlbench.grading import OUTPUT, Grade
from hlbench.records import require


def encode():
    standalone = handoff()
    grade = Grade(DELIVERY, collection=True, standalone=standalone)

    def run(directory):
        result = grade.solve("exec bash encode.sh /data/test/input /output/archive")
        if result["status"] == "ok":
            archive = directory / "archive"
            shutil.copyfile(OUTPUT / "archive", archive)
            result.update(
                length=archive.stat().st_size, archive_sha256=result["predictions"]["archive"]
            )
        return result

    grade.collect(run, SEALED)


def decode():
    grade = Grade(SEALED, standalone=os.environ["HML_PROFILE"] == "public")
    receipt = grade.prior
    require(
        not Path("/sandbox/data").exists()
        and not Path("/delivery").exists()
        and receipt["host"] != os.uname().nodename,
        "Dirty decoder environment",
    )

    def run(directory):
        archive = Path("/sandbox/input/archive")
        archive.parent.mkdir()
        shutil.copyfile(SEALED / "archive", archive)
        archive.chmod(0o444)
        os.utime(archive, (0, 0))
        require(submission.sha(archive) == receipt["archive_sha256"], "Changed archive")
        result = grade.solve("exec bash decode.sh /input/archive /output/restored")
        if result["status"] != "ok":
            return result
        # A directory named "archive" is invisible in the file manifest.
        # Never copy a trusted scorer input over a participant-created path.
        if (OUTPUT / "archive").exists():
            return dict(result, status="invalid_output", predictions=None)
        shutil.copyfile(archive, OUTPUT / "archive")
        return grade.score(
            result,
            directory,
            "--solution",
            str(SEALED / "program"),
            trusted={"archive": receipt["archive_sha256"]},
        )

    grade.finish(run)


if __name__ == "__main__":
    {"encode": encode, "decode": decode}[sys.argv[1]]()
