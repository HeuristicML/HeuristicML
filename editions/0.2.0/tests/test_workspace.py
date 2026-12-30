"""Trusted endpoint retries, isolation, source integrity and abrupt interruption."""

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from hlbench import box, workspace


def cli(request):
    proc = subprocess.run(
        [sys.executable, "-B", "-m", "hlbench.workspace"],
        input=request,
        text=True,
        capture_output=True,
        check=True,
    )
    return json.loads(proc.stdout)


class Fixture(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name).resolve()
        self.data = root / "data"
        for split in ("train", "dev", "test", "private"):
            (self.data / split).mkdir(parents=True)
        self.manifest = self.data / "manifest.json"
        self.manifest.write_text("{}")
        self.path = root / "trial"
        self.work = self.path / "work"
        self.output = self.path / "output"
        self.common = dict(
            root=str(root), data=str(self.data), task="rain", attempt="trial", image="fixture:1"
        )

    def call(self, seq, op, **args):
        return workspace.handle(dict(self.common, seq=seq, op=op, **args))


class Workspace(Fixture):
    def setUp(self):
        super().setUp()
        inspect = patch.object(box, "image_id", return_value="immutable")
        self.inspect = inspect.start()
        self.addCleanup(inspect.stop)
        self.started = self.call(0, "start")
        self.assertEqual(
            self.started, dict(image="immutable", manifest_sha256=box.sha(self.manifest))
        )

    def test_retries_and_invalid_requests(self):
        (self.work / "run.sh").write_text("original")
        self.assertEqual(self.started, self.call(0, "start"))
        self.assertEqual((self.work / "run.sh").read_text(), "original")
        self.assertIn("error", self.call(0, "start", task="vision"))
        self.assertIn("error", self.call(0, "start", attempt="../x"))
        self.assertIn("error", self.call(0, "start", root=str(self.data / "train")))
        self.assertIn("error", self.call(True, "shell", command="bad"))
        self.assertIn("error", self.call(1, "shell", command="bad", seconds=3601))
        self.assertIn("error", self.call(3, "restore", snapshot=True))
        self.assertIn("error", self.call(2, "nominate", files=["run.sh"]))  # stale
        self.assertIn("error", cli('{"op":"start"}\n{}'))
        self.assertEqual(cli(json.dumps(dict(self.common, op="start", seq=0))), self.started)

    def test_old_dev_scoring_helper_rejected_before_a_call(self):
        file = self.data / "dev/score.py"
        file.write_text("# old version\n")
        with self.assertRaisesRegex(RuntimeError, "development scorer"):
            workspace._environment(dict(self.common, task="detection"), self.data)
        file.write_bytes((Path(__file__).resolve().parents[1]/"tasks/detection/score.py").read_bytes())
        self.assertEqual(workspace._environment(dict(self.common, task="detection"), self.data)["image"],
                         "immutable")

    def test_changed_environment(self):
        with patch.object(box, "execute") as execute:
            self.inspect.return_value = "other-image"
            self.assertTrue(self.call(1, "shell", command="true")["infrastructure"])
            self.inspect.return_value = "immutable"
            self.manifest.write_text('{"changed":true}')
            self.assertTrue(self.call(1, "shell", command="true")["infrastructure"])
            execute.assert_not_called()

    def test_concurrent_retry_runs_once_and_filters_before_cache(self):
        synthetic_id = "abcdef0123456789abcdef01"
        command = "echo " + synthetic_id

        def run(image, args, mounts, seconds):
            self.assertEqual((image, seconds), ("immutable", 900))
            self.assertEqual(args, ["bash", "/hl-command.sh"])
            self.assertEqual(
                set(mounts), {"/data/train", "/data/dev", "/work", "/output", "/hl-command.sh"}
            )
            self.assertEqual({dst for dst, (_, rw) in mounts.items() if rw}, {"/work", "/output"})
            self.assertEqual(mounts[args[1]][0].read_text(), command)
            return dict(
                exit=137,
                timeout=True,
                oom=True,
                output=synthetic_id + "\n",
                usage={"cpu_s": 2.0, "peak_bytes": synthetic_id, "other": synthetic_id},
            )

        with patch.object(box, "execute", side_effect=run) as execute:
            with ThreadPoolExecutor(6) as pool:
                results = list(pool.map(lambda _: self.call(1, "shell", command=command), range(6)))
            execute.assert_called_once()
            self.assertTrue(all(reply == results[0] for reply in results))
            self.assertTrue(results[0]["timeout"] and results[0]["oom"])
            self.assertEqual(results[0]["usage"], {"cpu_s": 2.0})
            self.assertEqual(results[0]["feedback_filter"], {"id": 1})
            self.assertNotIn(synthetic_id, (self.path / "cache/1.json").read_text())
            self.assertIn("error", self.call(1, "shell", command="different"))
            execute.assert_called_once()

    def test_unknown_shell_effects_block_new_operations(self):
        with patch.object(box, "execute", side_effect=OSError("private details")) as execute:
            for seq in (1, 1, 2):
                result = self.call(seq, "shell", command="touch test", seconds=3600)
                self.assertTrue(result["infrastructure"])
                self.assertNotIn("private details", str(result))
            execute.assert_called_once()
            self.assertTrue(self.call(3, "nominate", files=["run.sh"])["infrastructure"])

    def test_docker_startup_error_and_guest_exit_are_distinct(self):
        daemon = dict(
            exit=125,
            oom=False,
            timeout=False,
            usage={},
            output="docker: Error response from daemon: private host path",
        )
        guest = dict(exit=125, oom=False, timeout=False, usage={"cpu_s": 0.2}, output="done")
        with patch.object(box, "execute", side_effect=[daemon, guest]):
            failure = self.call(1, "shell", command="true")
            self.assertTrue(failure["infrastructure"])
            self.assertNotIn("private", (self.path / "cache/1.json").read_text())
            self.assertEqual(self.call(2, "shell", command="exit 125")["exit"], 125)

    def test_filter_failure_never_returns_or_caches_raw_text(self):
        with (
            patch.object(box, "execute", return_value=dict(exit=0, output="private")),
            patch("hlbench.feedback.sanitize", side_effect=ValueError("private")),
        ):
            result = self.call(1, "shell", command="true")
            self.assertTrue(result["infrastructure"])
            self.assertNotIn("private", str(result))
            self.assertNotIn("private", (self.path / "cache/1.json").read_text())

    def test_source_validation_and_cached_failure(self):
        first = self.call(1, "nominate", files=["run.sh"])
        (self.work / "run.sh").write_text("echo ok")
        self.assertIn("error", first)
        self.assertEqual(self.call(1, "nominate", files=["run.sh"]), first)
        (self.work / "link").symlink_to("run.sh")
        (self.work / "bin").write_bytes(b"\xff")
        (self.work / "file").touch()
        os.link(self.work / "file", self.work / "hardlink")
        for seq, name in enumerate(
            ("run.sh", "link", "bin", "hardlink", "../private", "private", 7, []), 2
        ):
            result = self.call(seq, "nominate", files=["run.sh", name])
            self.assertEqual(set(result), {"error"})
            self.assertNotIn("private", result["error"])
        self.assertFalse(any((self.path / "snapshots").iterdir()))

    def test_work_root_must_not_redirect_to_another_directory(self):
        self.work.rename(self.path / "old-work")
        (self.data / "train/run.sh").write_text("wrong")
        self.work.symlink_to(self.data / "train", target_is_directory=True)
        self.assertTrue(self.call(1, "nominate", files=["run.sh"])["infrastructure"])
        self.assertFalse(any((self.path / "snapshots").iterdir()))

    def test_independent_snapshots_restore_and_tamper_rejection(self):
        (self.work / "run.sh").write_bytes(b"echo ok\r\n")
        (self.work / "run.sh").chmod(0o755)
        (self.work / "lib").mkdir()
        (self.work / "lib/code").write_text("π")
        first = self.call(1, "nominate", files=["run.sh", "lib/code"])
        frozen = self.path / "snapshots/1/solution"
        self.assertEqual(first, dict(snapshot=1, files_sha256=box.tree(frozen)))
        receipt = json.loads((frozen.parent / "submission.json").read_text())
        self.assertEqual(first["files_sha256"], receipt["files_sha256"])
        self.assertEqual(box.tree(frozen), box.tree(self.work))
        (self.work / "run.sh").write_text("echo changed")
        second = self.call(2, "nominate", files=["run.sh"])
        self.assertNotEqual(first["files_sha256"], second["files_sha256"])
        (self.work / "junk").touch()
        (self.output / "stale").touch()
        restored = self.call(3, "restore", snapshot=1)
        self.assertEqual(restored, dict(restored=1, files_sha256=box.tree(self.work)))
        self.assertTrue(os.access(self.work / "run.sh", os.X_OK))
        self.assertEqual((self.work / "run.sh").read_bytes(), b"echo ok\r\n")
        self.assertFalse(any(self.output.iterdir()))
        self.assertTrue((self.path / "retired/3/output/stale").is_file())
        (self.work / "new").touch()
        self.assertEqual(restored, self.call(3, "restore", snapshot=1))
        self.assertTrue((self.work / "new").is_file())
        (frozen / "run.sh").write_text("changed")
        self.assertTrue(self.call(4, "restore", snapshot=1)["infrastructure"])
        self.assertTrue((self.work / "new").is_file())

    def test_interrupted_nomination_and_restore(self):
        (self.work / "run.sh").write_text("initial")
        save = workspace._save

        def lose_reply(path, record):
            if "result" in record:
                raise OSError("lost reply")
            save(path, record)

        with patch.object(workspace, "_save", side_effect=lose_reply):
            self.assertTrue(self.call(1, "nominate", files=["run.sh"])["infrastructure"])
        (self.work / "run.sh").write_text("different")
        self.assertEqual(self.call(1, "nominate", files=["run.sh"])["snapshot"], 1)
        rename = Path.rename

        def interrupt(path, target):
            rename(path, target)
            if path == self.work:
                raise OSError("interrupted between renames")

        with patch.object(Path, "rename", new=interrupt):
            self.assertTrue(self.call(2, "restore", snapshot=1)["infrastructure"])
        self.assertTrue(self.call(3, "shell", command="true")["infrastructure"])
        self.assertEqual(self.call(2, "restore", snapshot=1)["restored"], 1)
        self.assertEqual((self.work / "run.sh").read_text(), "initial")
        self.assertEqual((self.path / "retired/2/work/run.sh").read_text(), "different")


@unittest.skipUnless(os.environ.get("HL_DOCKER_TEST"), "set HL_DOCKER_TEST=1 on Docker host")
class DockerWorkspace(Fixture):
    def test_long_script_and_real_mounts(self):
        self.common["image"] = os.environ.get("HL_WORKSPACE_TEST_IMAGE", box.IMAGE)
        self.assertIn("image", self.call(0, "start"))
        command = (
            """set -eu
test ! -e /data/test && test ! -e /data/private && test ! -e /data/manifest.json || exit 42
test ! -e /cache && test ! -e /snapshots || exit 43
test ! -w /hl-command.sh || exit 44
cat > run.sh <<'SCRIPT'
echo ok
#"""
            + "a" * 160000
            + "\nSCRIPT\necho once >> /output/probe\n"
        )
        request = json.dumps(dict(self.common, seq=1, op="shell", command=command, seconds=30))
        # Drop the reply pipe before the command runs, as on an SSH disconnect.
        with subprocess.Popen(
            [sys.executable, "-B", "-m", "hlbench.workspace"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        ) as proc:
            proc.stdout.close()
            proc.stdin.write(request.encode())
            proc.stdin.close()
            proc.wait(timeout=45)
            self.assertEqual(proc.stderr.read(), b"")
        self.assertEqual((self.output / "probe").read_text(), "once\n")
        result = cli(request)
        self.assertEqual(result.get("exit"), 0, result)
        self.assertEqual(cli(request), result)
        self.assertEqual((self.output / "probe").read_text(), "once\n")
        self.assertEqual(self.call(2, "nominate", files=["run.sh"])["snapshot"], 2)
        self.assertEqual(self.call(3, "restore", snapshot=2)["restored"], 2)
        self.assertFalse(any(self.output.iterdir()))


if __name__ == "__main__":
    unittest.main()
