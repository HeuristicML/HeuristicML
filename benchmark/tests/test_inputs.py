"""Task admission, immutable preparation and the offline Harbor package contract."""

import hashlib
import io
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from harbor.publisher.packager import Packager
from hlbench import audit, hub, prepare, records, submission, suite


class Inputs(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.name = "absolute-error"
        self.task = self.root / "tasks" / self.name
        self.data = self.root / "data" / self.name
        self.record = self.root / "study/inputs/absolute-error.json"
        self.benchmark = suite.ROOT
        shutil.copytree(self.benchmark / "examples" / self.name, self.task)
        self.enterContext(patch.object(suite, "ROOT", self.root))
        self.enterContext(
            patch.dict(
                os.environ, HML_HOME=str(self.root / "study"), HML_DATA=str(self.data.parent)
            )
        )

    def prepare(self, *args):
        with (
            patch.object(sys, "argv", ["prepare", self.name, *args]),
            patch("sys.stdout", io.StringIO()),
            patch("sys.stderr", io.StringIO()),
        ):
            prepare.main()

    def test_contract_at_installation_and_in_guest(self):
        declaration = self.task / "task.toml"
        original = declaration.read_text()
        guest = self.root / "definition"
        shutil.copytree(self.task, guest)
        self.assertEqual(suite.definition(guest), suite.definition(suite.package(self.name)))
        for text in (
            original.replace("example/absolute-error", "example/wrong"),
            original + '\n[[artifacts]]\nsource = "/more"\n',
            original.replace('["run.sh"]', '["run.sh", "second.sh"]'),
            original.replace('["run.sh"]', '["../other"]'),
        ):
            with self.subTest(text=text):
                declaration.write_text(text)
                with self.assertRaises(ValueError):
                    audit.Task(suite.package(self.name))

    def test_reject_override_and_keep_existing_inputs(self):
        target = self.root / "elsewhere"
        for args in (("--root", str(target)), (f"--root={target}",), ("--ro", str(target))):
            with self.assertRaises(SystemExit):
                self.prepare(*args)
        self.assertFalse(target.exists())
        self.assertFalse(self.data.exists())
        self.prepare()
        original = submission.tree(self.data)
        marker = self.root / "ran"
        (self.task / "prepare.py").write_text(f"open({str(marker)!r}, 'w').close()")
        with self.assertRaises(FileExistsError):
            self.prepare()
        self.assertFalse(marker.exists())
        self.assertEqual(submission.tree(self.data), original)
        shutil.rmtree(self.data)
        with self.assertRaises(FileExistsError):
            self.prepare()
        self.assertFalse(marker.exists())

    def test_failed_recipe_or_audit_does_not_publish(self):
        recipe = self.task / "prepare.py"
        original = recipe.read_text()
        for change, error in (
            ("raise SystemExit(1)", subprocess.CalledProcessError),
            ("(root / 'extra').write_text('changed')", ValueError),
            ("(root / 'extra').hardlink_to(root / 'test/input')", ValueError),
        ):
            recipe.write_text(original + "\n" + change)
            with self.assertRaises(error):
                self.prepare()
            self.assertFalse(self.record.exists())
            self.assertEqual(list(self.data.parent.iterdir()), [])

    def test_registration_recovers_from_complete_unregistered_data(self):
        with patch.object(prepare, "create", side_effect=OSError("interrupted")):
            with self.assertRaisesRegex(OSError, "interrupted"):
                self.prepare()
        self.assertFalse(self.record.exists())
        files = submission.tree(self.data)
        with self.assertRaises(FileExistsError):
            self.prepare()
        self.prepare("--check")
        fp = records.read(self.record)
        self.assertEqual(fp["content_sha256"], audit.digest(files))
        self.assertEqual(fp["public_sha256"], audit.digest({}))
        self.assertEqual(fp["manifest_sha256"], files["manifest.json"])
        self.assertEqual(submission.tree(self.data), files)
        self.prepare("--check")
        (self.data / "private/target").write_text("changed")
        with self.assertRaises(ValueError):
            self.prepare("--check")
        self.assertEqual(records.read(self.record), fp)

    def test_ordered_and_file_hashes_share_one_read_per_audit(self):
        self.prepare()
        sequence = ["train/a.wav", "dev/b.wav"]  # Deliberately different from inventory order.
        for name in sequence:
            (self.data / name).write_bytes(name.encode() * 100000)
        combined = hashlib.sha256(b"".join((self.data / name).read_bytes() for name in sequence))
        (self.task / "tests/audit.py").write_text(
            "from hashlib import sha256\n"
            "from hlbench.audit import require\n"
            "def check_data(root, manifest, files):\n"
            "    h = sha256()\n"
            f"    for name in {sequence!r}:\n"
            "        require(name in files, 'Missing file')\n"
            "        files.hash_into(name, h)\n"
            f"    require(h.hexdigest() == {combined.hexdigest()!r}, 'Wrong sequence')\n"
            f"    return {sequence!r} + ['test/input', 'private/target']\n"
        )
        expected = submission.tree(self.data)
        for _ in range(2):
            with (
                patch("builtins.open", wraps=open) as opened,
                patch("io.open", wraps=io.open) as streams,
            ):
                task = audit.Task(self.task)
                fp = task.fingerprint(self.data, task.checks())
            self.assertEqual(fp["content_sha256"], audit.digest(expected))
            self.assertEqual(fp["public_sha256"], audit.digest({k: expected[k] for k in sequence}))
            reads = [c.args[0] for c in opened.call_args_list + streams.call_args_list]
            for name in sequence:
                self.assertEqual(reads.count(self.data / name), 1)

    def test_harbor_package_and_matching_installation(self):
        self.prepare()
        dataset = self.root / "dataset"
        manifest = hub.export(dataset, [self.name])
        self.assertEqual(
            hub.check(dataset, [self.name]).compute_content_hash(), manifest.compute_content_hash()
        )
        package = dataset / self.name
        digest, files = Packager.compute_content_hash(self.task)
        self.assertEqual(
            set(submission.tree(package)), {p.relative_to(self.task).as_posix() for p in files}
        )
        self.assertEqual(manifest.tasks[0].digest, "sha256:" + digest)
        self.assertEqual(
            manifest.files[0].digest, "sha256:" + submission.sha(dataset / "definitions.json")
        )
        self.assertFalse((package / "prepare.py").exists())
        # Exercise the unpacked scorer with the matching installation's prepared data.
        pred = self.root / "pred"
        pred.mkdir()
        (pred / "predictions").mkdir()

        def score():
            return subprocess.run(
                [
                    sys.executable,
                    "-B",
                    package / "tests/score.py",
                    "--root",
                    self.data,
                    "--pred",
                    pred,
                    "--out",
                    self.root / "out",
                ],
                cwd=self.root,
                env=dict(os.environ, PYTHONPATH=str(self.benchmark)),
                capture_output=True,
            )

        self.assertEqual(score().returncode, os.EX_DATAERR)
        (pred / "predictions").rmdir()
        shutil.copyfile(self.data / "test/input", pred / "predictions")
        result = score()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(records.read(self.root / "out/metrics.json")["score"], 101)
        (self.task / "review.md").unlink()
        self.assertEqual(Packager.compute_content_hash(self.task)[0], digest)
        with self.assertRaises(ValueError):
            hub.check(dataset, [self.name])
