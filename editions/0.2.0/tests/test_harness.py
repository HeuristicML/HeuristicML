"""Deterministic harness checks. No paid calls, credentials or project dataset."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from hlbench.api import Ledger, price, verified, respond
from hlbench.box import freeze, tree, inputs, develop, execute, image_id
from hlbench.evaluate import replay

class Tests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.ledger = Ledger(self.root)

    def test_prices(self):
        self.assertEqual(price(dict(input_tokens=11, output_tokens=22,
            input_tokens_details=dict(cache_write_tokens=0, cached_tokens=0))), 0.000968)
        self.assertEqual(price(dict(input_tokens=1054, output_tokens=113,
            input_tokens_details=dict(cache_write_tokens=1051, cached_tokens=0))),0.015054)
        self.assertEqual(price(dict(input_tokens=272001, output_tokens=11,
            input_tokens_details=dict(cache_write_tokens=1, cached_tokens=270000))),0.24868)
        self.assertEqual(price(dict(input_tokens=12000, output_tokens=500)),0.14)
        with self.assertRaises(ValueError):
            price(dict(input_tokens=1, output_tokens=0,input_tokens_details=dict(cached_tokens=10)))

    def test_verification(self):
        sample=dict(model="gpt-6.3-astra",reasoning=dict(effort="max"),service_tier="default")
        self.assertTrue(verified(sample))
        for v in [dict(model="gpt-6.3"),dict(model="gpt-6.3-astra-backup"),
                  dict(reasoning=dict(effort="xhigh")),dict(service_tier="priority"),dict(reasoning=None)]:
            self.assertFalse(verified({**sample,**v}))

    def test_simultaneous(self):
        def reserve(i):
            try:
                return self.ledger.reserve(str(i), 30, 30)
            except RuntimeError:
                return None
        with ThreadPoolExecutor(10) as pool:
            txns=[t for t in pool.map(reserve,range(20)) if t]
        self.assertEqual(len(txns),6)
        self.ledger.settle(txns[0],event="charge",usd=11)
        self.assertEqual(self.ledger.balance(),dict(charge=11,reserve=150))
        with self.assertRaises(RuntimeError):
            self.ledger.reserve(txns[0]["attempt"],20,30)

    def test_ambiguous_error_retained(self):
        with patch("hlbench.api.request.urlopen",side_effect=TimeoutError):
            with self.assertRaises(TimeoutError):
                respond("fake",self.ledger,"a",5,"x")
        self.assertGreater(self.ledger.balance()["reserve"],0)
        self.assertNotIn("fake", self.ledger.path.read_text())

    def test_submission(self):
        (self.root/"run.sh").write_text("true")
        self.assertEqual(list(freeze(self.root, ["run.sh"], "rain")),["run.sh"])
        with self.assertRaises(ValueError):
            freeze(self.root, ["run.sh"], "compression")
        for bad in ("../file","/tmp/file","a/../b","hi//t",".git/config"):
            with self.assertRaises(ValueError):
                freeze(self.root, ["run.sh",bad], "rain")
        (self.root/"link").symlink_to("run.sh")
        with self.assertRaises(ValueError):
            freeze(self.root, ["run.sh","link"], "rain")
        with self.assertRaises(ValueError):
            tree(self.root)
        (self.root/"link").unlink()
        os.mkfifo(self.root/"pipe")
        with self.assertRaises(ValueError):
            tree(self.root)

    def test_visibility(self):
        self.assertEqual(set(inputs(self.root)),{"/data/train","/data/dev"})
        self.assertEqual(set(inputs(self.root, True)),{"/data/train","/data/dev","/data/test"})

    @unittest.skipUnless(os.environ.get("HL_DOCKER_TEST"),"set HL_DOCKER_TEST=1 on Docker host")
    def test_cpu_on_deadline_and_separate_command_output(self):
        for cmd, seconds, hit in [
            ("echo diagnostics >&2; echo 'HL_USAGE={\"cpu_s\":12345678}'", 15, False),
            ("trap '' TERM; echo diagnostics >&2; (while :; do :; done) & wait", 2, True),
        ]:
            with self.subTest(hit=hit):
                result = execute("hlbench:1", ["bash", "-c", cmd], {}, seconds, memory="256m")
                self.assertEqual(result["timeout"], hit)
                self.assertEqual(result["exit"], 137 if hit else 0)
                self.assertIn("diagnostics", result["output"])
                self.assertGreater(result["usage"]["cpu_s"], 0)
                self.assertLess(result["usage"]["cpu_s"], 4 * (seconds + 1))

    @unittest.skipUnless(os.environ.get("HL_DOCKER_TEST"),"set HL_DOCKER_TEST=1 on Docker host")
    def test_container_boundaries(self):
        root=self.root
        for name in ["train","dev","test","private"]:
            (root/name).mkdir()
        (root/"test/source.de").write_text("quelle test inhalt hier\n")
        (root/"private/reference.en").write_text("this is a sentence\n")
        (root/"manifest.json").write_text("{}")
        common=dict(task="translation",root=str(root),data=str(root),attempt="check",image="hlbench:1")
        develop(dict(common,op="start"))
        r=develop(dict(common,op="shell",seconds=20,command="""
            set -eu
            test ! -e /data/test
            test ! -e /data/private
            test ! -e /data/manifest.json
            test ! -e /var/run/docker.sock
            test ! -e /bench
            test -z "${OPENAI_API_KEY:-}"
            python -c 'import socket, pathlib; assert all(n=="lo" or not int(pathlib.Path("/sys/class/net",n,"flags").read_text(),16)&1 for _,n in socket.if_nameindex()); assert len(open("/proc/net/route").read().splitlines())==1'
            if touch /data/train/new; then exit 42; fi
            echo stale >/output/stale
            touch /work/stale
        """))
        self.assertEqual(r['exit'],0,r)
        sol=root/"submitted"
        sol.mkdir()
        (sol/"run.sh").write_text("""
            set -eu
            test -e /data/test/source.de
            test ! -e /data/private
            test ! -e /data/manifest.json
            test ! -e /output/stale
            test ! -e /work/stale
            test -z "${OPENAI_API_KEY:-}"
            echo 'this is a sentence' > /output/predictions.en
        """)
        report=replay("translation",root,sol,root/"result")
        self.assertAlmostEqual(report["score"],100.0)
        with self.assertRaises(FileExistsError):
            replay("translation",root,sol,root/"result")
        r=execute(image_id("hlbench:1"),["bash","-c","sleep 8"],{},1)
        self.assertTrue(r['timeout'])

if __name__=="__main__":
    unittest.main()
