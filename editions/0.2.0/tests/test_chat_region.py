"""Synthetic domestic chat and MiniMax service receipts. No network access."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from hlbench import chat, transport
from hlbench.funding import Account, Book, money
from hlbench.protocol import TOOLS, action
from hlbench.providers import PROVIDERS


def response(model="MiniMax-M4"):
    call = dict(type="function", id="sample", function=dict(name="finish", arguments='{"snapshot":1}'))
    message = dict(role="assistant", content="", reasoning_content="private", tool_calls=[call])
    return dict(
        model=model,
        choices=[dict(finish_reason="tool_calls", message=message)],
        usage=dict(
            prompt_tokens=100_000,
            completion_tokens=10_000,
            prompt_tokens_details=dict(cached_tokens=80_000),
        ),
    )


class RegionalChat(unittest.TestCase):
    def test_beijing_auto_cache_and_continuation(self):
        self.assertEqual(
            chat.ENDPOINTS["qwen4-max"],
            ("cn-beijing.maas.qianwenaiapi.com", "/compatible-mode/v1/chat/completions"),
        )
        start = dict(role="user", text="sample")
        follow = dict(role="tool", results=[dict(id="sample", output="result")])
        for encrypted in (False, True):
            obj = response("qwen4-max")
            message = obj["choices"][0]["message"]
            if encrypted:
                message["encrypted_content"] = "opaque"
            reply = chat.parse(obj, effort="xhigh")
            self.assertTrue(transport.verified("qwen", reply))
            self.assertEqual(reply["text"], "")
            self.assertEqual(reply["calls"][0]["arguments"], {"snapshot": 1})
            body = chat.payload([start, reply, follow], TOOLS, 65536, model="qwen4-max", effort="xhigh")
            self.assertEqual(body["messages"][1], message)
            self.assertEqual(body["messages"][-1]["tool_call_id"], "sample")
            self.assertTrue(body["enable_thinking"] and body["preserve_thinking"])
            self.assertEqual(body.get("thinking_display"), "summarized" if encrypted else None)
            self.assertEqual(body["prompt_cache_options"], {"mode": "implicit", "ttl": "5m"})
            self.assertEqual(body["max_completion_tokens"], 65536)
            self.assertEqual(body["reasoning_effort"], "xhigh")
            self.assertFalse(body["parallel_tool_calls"])
        for model in ("MiniMax-M4", "deepseek-flash"):
            body = chat.payload([start], TOOLS, 65536, model=model, effort="max")
            self.assertNotIn("prompt_cache_options", body)
            self.assertNotIn("preserve_thinking", body)

    def test_cache_ttl_totals_are_disjoint(self):
        for short, hour, nanos in (
            (0, 0, 540_000_000),
            (20_000, 0, 590_000_000),
            (8_000, 12_000, 680_000_000),
            (0, 20_000, 740_000_000),
        ):
            obj = response("qwen4-max")
            if short + hour:
                obj["usage"]["prompt_tokens_details"].update(
                    cache_write_tokens=short + hour,
                    cache_creation_input_tokens=short + hour,
                    cache_creation=dict(ephemeral_5m_input_tokens=short, ephemeral_1h_input_tokens=hour),
                )
            usage = chat.parse(obj, effort="xhigh")["usage"]
            self.assertEqual(usage["cache_write_tokens"], short + hour)
            self.assertEqual(usage["cache_write_1h_tokens"], hour)
            self.assertEqual(PROVIDERS["qwen"].native_nanos(usage), nanos)

    def test_inconsistent_cache_counts_hold(self):
        for fields in (
            dict(cache_write_tokens=20_001),
            dict(cache_write_tokens=5000, cache_creation_input_tokens=4000),
            dict(cache_write_tokens=5000, cache_creation={"ephemeral_1h_input_tokens": 6000}),
            dict(cache_creation={"ephemeral_5m_input_tokens": -1}),
        ):
            obj = response("qwen4-max")
            obj["usage"]["prompt_tokens_details"].update(fields)
            with self.assertRaisesRegex(chat.ChatError, "inconsistent_cache"):
                chat.parse(obj, effort="xhigh")

    def test_minimax_service_error_blocks_valid_call_and_preserves_usage(self):
        for code, flag, status in (
            (1026, None, "refused"),
            (1027, None, "refused"),
            (0, "input_sensitive", "refused"),
            (0, "output_sensitive", "refused"),
            (2013, None, "failed"),
            (1002, None, "failed"),
            (999999, None, "failed"),
        ):
            obj = response()
            obj["base_resp"] = dict(status_code=code, status_msg="untrusted detail")
            if flag:
                obj[flag] = True
            reply = chat.parse(obj, effort="max")
            self.assertTrue(transport.verified("m4", reply))
            self.assertEqual((reply["status"], reply["calls"], reply["text"]), (status, [], ""))
            self.assertIsNone(action(reply, 3600, 1)[0])
            self.assertNotIn("untrusted detail", json.dumps(reply))
            self.assertNotIn("message", reply["raw"])
            self.assertEqual(reply["usage"]["output_tokens"], 10_000)
        ok = response()
        ok.update(base_resp={"status_code": 0}, input_sensitive=False, output_sensitive=False)
        self.assertEqual(chat.parse(ok, effort="max")["status"], "completed")

    def test_unmetered_error_holds_reservation_without_reposting(self):
        obj = dict(base_resp=dict(status_code=1026, status_msg="untrusted detail"))
        with tempfile.TemporaryDirectory() as tmp, patch.object(chat, "generate") as generate:
            generate.side_effect = lambda *a, **kw: chat.parse(obj, effort="max")
            book = Book(tmp)
            account = Account("MINIMAX", "MINIMAX", money(10), "synthetic")
            for _ in range(2):
                with self.assertRaises(transport.Interrupted) as exc:
                    transport.funded_once(
                        book, account, "trial", 1, Path(tmp) / "turn", "m4",
                        [dict(role="user", text="sample")],
                    )
                issue = exc.exception.issue
                self.assertEqual(issue["code"], "minimax_1026")
                self.assertFalse(issue["retryable"] or issue["unbilled"])
                self.assertNotIn("untrusted detail", json.dumps(issue))
            generate.assert_called_once()
            row, = book.rows()
            self.assertEqual(row["outcome"], "hold")
            self.assertIsNone(row["billed"])
            self.assertGreater(row["reserved"], 0)
