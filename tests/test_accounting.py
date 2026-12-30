"""Exercise Responses receipt and cost handling without external calls."""
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

from hlbench.api import Ledger, respond, dump
from hlbench.report import campaign

class Reply(io.BytesIO):
    headers={"x-request-id":"request-fixture"}
    def __init__(self, **fields):
        data=dict(model="gpt-6.3-astra", reasoning={"effort":"max"},service_tier="default",
                  id="resp_test",status="completed",output=[],
                  usage={"input_tokens":11,"output_tokens":22,"output_tokens_details":{"reasoning_tokens":15},
                         "input_tokens_details":{"cached_tokens":0,"cache_write_tokens":0}})
        super().__init__(json.dumps({**data,**fields}).encode())

class Billing(unittest.TestCase):
    def setUp(self):
        td=tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.path=Path(td.name)
        self.ledger=Ledger(self.path)

    def test_wrong_effort_is_charged_and_blocked(self):
        with patch("hlbench.api.request.urlopen",return_value=Reply(reasoning=dict(effort="high"))):
            with self.assertRaises(RuntimeError):
                respond("fake",self.ledger,"preflight",2,"hi")
        self.assertEqual(self.ledger.balance(),dict(charge=0.000968,reserve=0))
        with self.assertRaises(ValueError):
            campaign(self.path)

    def test_background_has_one_charge(self):
        replies=[Reply(status="queued",usage=None),Reply(status="in_progress",usage=None), Reply()]
        with patch("hlbench.api.request.urlopen",side_effect=replies) as send, patch("hlbench.api.time.sleep"):
            respond("fake",self.ledger,"preflight",2,"hi",background=True)
            self.assertEqual([args[0][0].get_method() for args in send.call_args_list],["POST","GET","GET"])
        self.assertEqual(campaign(self.path,True)["billed"],dict(charge=0.000968,reserve=0))

    def test_no_usage_preserves_hold(self):
        with patch("hlbench.api.request.urlopen",return_value=Reply(status="failed",usage=None)):
            with self.assertRaises(RuntimeError):
                respond("fake",self.ledger,"preflight",2,"hi",background=True)
        with self.assertRaises(ValueError):
            campaign(self.path,True)
        r=json.loads(self.ledger.path.read_text().splitlines()[-1])
        dump(self.path/"incidents.json",{r["txn"]:dict(held_usd=r["usd"],reason="server_error",attempt="preflight")})
        self.assertEqual(campaign(self.path,True)["billed"],dict(charge=0,reserve=r["usd"]))

    def test_nonbillable_rejection(self):
        exc=HTTPError("https://example.invalid",400,"reject",{},io.BytesIO(b'{"error":{"code":"bad_request"}}'))
        with patch("hlbench.api.request.urlopen",side_effect=exc):
            with self.assertRaises(RuntimeError):
                respond("fake",self.ledger,"preflight",2,"hi")
        self.assertEqual(self.ledger.balance(),dict(charge=0,reserve=0))

if __name__=="__main__":
    unittest.main()
