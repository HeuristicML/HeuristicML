"""No provider access. Test wire formats, failures and real ledger recovery."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from hlbench import astra, carbon, chat, classics, comparison, opus, preflight, status, transport
from hlbench.funding import Account, Book, CreditLimit, money
from hlbench.providers import PROVIDERS, validate_roster
from hlbench.protocol import RULES, TOOLS, digest
from research.studies.authoring.waves import published_trials


def envelope(model="deepseek-flash"):
    return dict(
        model=model,
        usage=dict(
            prompt_tokens=1100,
            completion_tokens=37,
            prompt_cache_hit_tokens=1000,
            prompt_cache_miss_tokens=100,
            completion_tokens_details={"reasoning_tokens": 21},
        ),
        choices=[
            dict(
                finish_reason="tool_calls",
                message=dict(
                    role="assistant",
                    content="",
                    reasoning_content="opaque provider field",
                    tool_calls=[
                        dict(
                            type="function",
                            id="op",
                            function=dict(
                                name="shell", arguments='{"command":"echo ready","seconds":0}'
                            ),
                        )
                    ],
                ),
            )
        ],
    )


class Expansion(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.start = [dict(role="user", text="Synthetic request")]

    def test_official_payloads(self):
        validate_roster(RULES["models"])
        with self.assertRaises(ValueError):
            validate_roster({"luna": dict(model="other", effort="max")})
        for k, method in [("luna", astra.payload), ("haiku", opus._payload), ("helium", carbon._body)]:
            p = PROVIDERS[k]
            obj = method(self.start, TOOLS, 65536, model=p.MODEL, effort=p.EFFORT)
            body = json.loads(obj) if isinstance(obj, bytes) else obj
            self.assertEqual(body["model"], p.MODEL)
            self.assertIn(p.EFFORT, json.dumps(body))
            self.assertNotIn("speed", body)
            self.assertIn(
                65536,
                [
                    body.get("max_output_tokens"),
                    body.get("max_tokens"),
                    body.get("generation_config", {}).get("max_output_tokens"),
                ],
            )

    def test_roundtrip_tools_and_private_continuation(self):
        for name in ("flash", "m4", "qwen"):
            p = PROVIDERS[name]
            r = chat.parse(envelope(p.MODEL), effort=p.EFFORT)
            self.assertTrue(transport.verified(name, r))
            self.assertEqual(r["usage"]["cached_tokens"], 1000)
            self.assertEqual(r["calls"][0]["arguments"]["seconds"], 0)
            follow = dict(role="tool", results=[dict(id="op", name="shell", output="ok")])
            history = [*self.start, r, follow]
            body = chat.payload(history, TOOLS, 65536, model=p.MODEL, effort=p.EFFORT)
            self.assertEqual(body["messages"][1]["reasoning_content"], "opaque provider field")
            self.assertEqual(body["messages"][-1]["tool_call_id"], "op")
            self.assertEqual(body["reasoning_effort"], p.EFFORT)
            self.assertEqual(body["model"], p.MODEL)
            self.assertNotIn("opaque provider field", r["text"])
            self.assertFalse(transport.verified(name, dict(r, model="unexpected-route")))

    def test_client_failures_keep_metered_usage(self):
        for reason, expected in [
            ("length", "incomplete"),
            ("content_filter", "refused"),
            ("unknown", "failed"),
        ]:
            response = envelope()
            response["choices"][0]["finish_reason"] = reason
            r = chat.parse(response, effort="max")
            self.assertEqual((r["status"], r["calls"]), (expected, []))
            self.assertEqual(r["usage"]["output_tokens"], 37)
        response = envelope()
        response["usage"]["prompt_cache_miss_tokens"] = 999
        with self.assertRaises(chat.ChatError):
            chat.parse(response, effort="max")

    def test_prices_and_thresholds(self):
        # 1M total input, 0.5M read, 0.25M written, 0.25M uncached, 1M output.
        u = dict(
            input_tokens=1000000, cached_tokens=500000, cache_write_tokens=250000, output_tokens=1000000
        )
        for k, expected in dict(
            luna=0.8725, haiku=2.80625, helium=8.2875, flash=1.3463089, m4=3.525, qwen=5.3546375
        ).items():
            self.assertEqual(PROVIDERS[k].price(u), expected, k)
            with self.assertRaises(ValueError):
                PROVIDERS[k].price(dict(u, cached_tokens=800000))
        for k, threshold, factor in [("luna", 272000, 2), ("haiku", 100000, 5)]:
            price = PROVIDERS[k].price
            low = price(dict(input_tokens=threshold, output_tokens=0, cache_write_tokens=0))
            high = price(dict(input_tokens=threshold + 1, output_tokens=0, cache_write_tokens=0))
            self.assertAlmostEqual(high, low * factor, places=5)
        self.assertEqual(PROVIDERS["flash"].price(dict(u, created_utc_s=1728086400)), 0.6731545)

    def test_transaction_guard_and_online_probe_adapter(self):
        conf = dict(rules=RULES, files={"source": "sealed"})
        transport.write(self.root / "freeze.json", conf)
        key = "not-a-real-key"
        acct = Account("DEEPSEEK", "DEEPSEEK", money(5), key)

        def generate(secret, history, tools, limit, save, **kw):
            self.assertEqual(secret, key)
            obj = envelope()
            if len(history) > 1:
                nonce = json.loads(history[-1]["results"][0]["output"])["result"]["output"]
                message = obj["choices"][0]["message"]
                message["tool_calls"][0]["function"] = dict(
                    name="finish", arguments=json.dumps(dict(snapshot=int(nonce)))
                )
            return chat.parse(obj, effort="max")

        with patch.object(chat, "generate", side_effect=generate) as generate_mock:
            for _ in range(2):
                preflight.probe(self.root, conf, "flash", acct)
            self.assertEqual(generate_mock.call_count, 2)
        preflight.require_probe(self.root, conf, "flash", acct)
        with self.assertRaises(ValueError):
            preflight.require_probe(self.root, {**conf, "files": {}}, "flash", acct)
        self.assertEqual(len(Book(self.root).rows()), 2)
        with patch.object(classics, "identity", side_effect=AssertionError):
            report = status.snapshot(self.root)
        self.assertEqual(report["preflight"]["cached_tokens"], 2000)
        self.assertNotIn(key, json.dumps(report))

    def test_campaign_identity_and_cpu_visibility(self):
        conf = dict(rules=RULES, files={"source": "old"})
        transport.write(self.root / "freeze.json", conf)
        record = classics.initial("luna-rain-1", "luna", "rain", 1, digest(conf))
        record["unknown_cpu_steps"] = 1
        path = self.root / "attempts/luna-rain-1/state.json"
        transport.write(path, record)
        state = status.snapshot(self.root)
        self.assertEqual(state["models"]["luna"]["missing_cpu"], 1)
        self.assertEqual(state["issues"][0]["trial"], "luna-rain-1")
        self.assertFalse((self.root / "funding.sqlite").exists())
        transport.write(path, dict(record, freeze="wrong"))
        with self.assertRaises(ValueError):
            status.snapshot(self.root)

    def test_failed_provider_does_not_block_others(self):
        with (
            patch.object(preflight, "account"),
            patch.object(preflight, "probe", side_effect=[CreditLimit("TEST"), None]) as probe,
        ):
            failures = preflight.check_models(self.root, {}, ["flash", "luna"], None)
        self.assertEqual(set(failures), {"flash"})
        self.assertEqual(probe.call_count, 2)

    def test_preflight_source_mismatch_blocks_before_any_request(self):
        conf = dict(
            files=classics.identity(),
            rules=RULES,
            tools=TOOLS,
            tasks={task: {"data": {"image_id": "synthetic"}} for task in RULES["tasks"]},
        )
        with (
            patch.object(preflight, "worker") as local,
            patch.object(
                preflight.subprocess,
                "run",
                return_value=type("Remote", (), {"stdout": '{"files": {}, "ready": true}'})(),
            ) as remote,
        ):
            with self.assertRaisesRegex(ValueError, "Worker differs"):
                preflight.check_worker(conf, host="example", source_only=True)
            conf["files"] = {}
            with self.assertRaisesRegex(ValueError, "Source differs"):
                preflight.check_worker(conf)
            local.assert_not_called()
            remote.assert_called_once()

    def test_cohort_sizes_are_derived(self):
        for n in (1, 3, 6, 9):
            subset = {k: dict(model=p.MODEL, effort=p.EFFORT) for k, p in list(PROVIDERS.items())[:n]}
            with patch.dict(comparison.RULES, models=subset):
                plan = comparison.build([], {})
                self.assertEqual(len(plan["cells"]), n * 6)
                self.assertEqual(len(plan["trials"]), n * 12)
                for r in plan["trials"]:
                    if r["wave"] == 1:
                        r.update(status="refused", delivered=False, eligibility="unavailable")
                plan["published_waves"] = 1
                self.assertEqual(len(published_trials(plan, RULES)), 6 * n)
                plan["trials"][0] = plan["trials"][1]
                with self.assertRaises(ValueError):
                    published_trials(plan, RULES)
