"""D059. Only synthetic API responses and disposable campaign records."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from hlbench import (
    api,
    chat_completions,
    interactions,
    preflight,
    protocol,
    records,
    responses,
    status,
    transport,
)


class GenerationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.campaign = self.root / "campaign"
        self.conf = {"rules": dict(protocol.RULES, tasks={"translation": {}})}
        records.write(self.campaign / "freeze.json", self.conf)
        self.credentials = self.root / "keys"
        self.credentials.touch(mode=0o600)
        self.credentials.write_text("OPENAI_API_KEY=fixture-key\n")

    def test_preflight_uses_two_verified_answers_without_a_balance(self):
        def generate(key, history, tools, limit, save, **kw):
            self.assertEqual(key, "fixture-key")
            first = len(history) == 1
            args = (
                {"command": "echo ready", "seconds": 0, "background": False}
                if first
                else {"snapshot": 314159}
            )
            return {
                "model": kw["model"],
                "effort": kw["effort"],
                "role": "assistant",
                "status": "completed",
                "raw": {"tier": "default"},
                "usage": {"input_tokens": 6, "output_tokens": 3},
                "calls": [
                    {"id": "test", "name": "shell" if first else "finish", "arguments": args}
                ],
            }

        with (
            patch.object(preflight.secrets, "randbelow", return_value=214159),
            patch.object(responses, "generate", side_effect=generate) as client,
        ):
            for _ in range(2):
                self.assertEqual(
                    preflight.check_models(self.campaign, self.conf, ["luna"], self.credentials), {}
                )
        self.assertEqual(client.call_count, 2)
        self.assertFalse((self.campaign / "funding.sqlite").exists())
        for path in self.campaign.rglob("*.json"):
            self.assertNotIn("fixture-key", path.read_text())
        setup = status.snapshot(self.campaign)["preflight"]
        self.assertEqual(
            (setup["calls"], setup["input_tokens"], setup["output_tokens"]), (2, 12, 6)
        )
        self.assertIsNone(setup["cached_tokens"])
        answer = next(self.campaign.glob("preflight/luna/*/1/answer.json"))
        records.write(answer, {})
        with self.assertRaisesRegex(ValueError, "Changed preflight"):
            preflight.require_probe(self.campaign, self.conf, "luna")

    def test_ambiguous_post_does_not_run_again(self):
        args = ("trial", 1, self.root / "turn", "luna", [])
        with patch.object(responses, "generate", side_effect=KeyboardInterrupt) as client:
            with self.assertRaises(KeyboardInterrupt):
                transport.generate_once(*args, key="fixture-key")
            with self.assertRaisesRegex(transport.Interrupted, "unknown_post"):
                transport.generate_once(*args, key="fixture-key")
            self.assertEqual(client.call_count, 1)

    def test_synchronous_providers_never_post_on_unexpected_resume(self):
        for alias in ("haiku", "flash", "m4", "qwen"):
            with self.subTest(alias=alias), patch("http.client.HTTPSConnection") as connection:
                folder = self.root / alias
                args = ("trial", 1, folder, alias, [dict(role="user", text="test")])
                connection.return_value.request.side_effect = KeyboardInterrupt
                with self.assertRaises(KeyboardInterrupt):
                    transport.generate_once(*args, key="fixture")
                connection.reset_mock()
                records.write(folder / "background.json", {"id": "unexpected"})
                with self.assertRaises(transport.Interrupted) as fault:
                    transport.generate_once(*args, key="fixture")
                self.assertEqual(fault.exception.issue["disposition"], "unknown")
                connection.assert_not_called()

    def test_pending_action_binds_history_and_tools(self):
        def disconnect(key, history, tools, limit, save, **kwargs):
            save({"id": "resp_pending"})
            raise responses.ProviderError("poll_timeout", retryable=True)

        args = ("trial", 1, self.root / "turn", "luna")
        history = [{"role": "user", "text": "original"}]
        with patch.object(responses, "generate", side_effect=disconnect) as client:
            with self.assertRaises(transport.Interrupted):
                transport.generate_once(*args, history, key="fixture")
            for messages, tools in [
                ([dict(history[0], text="changed")], protocol.TOOLS),
                (history, protocol.TOOLS[:-1]),
            ]:
                with self.assertRaisesRegex(RuntimeError, "identity changed"):
                    transport.generate_once(*args, messages, key="fixture", tools=tools)
            self.assertEqual(client.call_count, 1)

    def test_refusal_requires_specific_terminal_evidence(self):
        payload = dict(
            status="failed", id="second", model="gemini-helium", errors=[{"code": "SAFETY"}]
        )
        with patch.object(interactions, "_request", return_value=payload) as client:
            args = ("trial", 2, self.root / "call", "helium", [{"role": "user", "text": "test"}])
            for _ in range(2):
                reply, meta = transport.generate_once(*args, key="fixture")
                self.assertEqual(
                    (reply["status"], reply["calls"], meta["usage"]), ("refused", [], None)
                )
            self.assertEqual(client.call_count, 1)
        with self.assertRaises(interactions.InteractionError):
            interactions._result(
                dict(payload, errors=[{"code": "INTERNAL"}]),
                64,
                effort="xhigh",
                context_window=1048576,
            )
        with self.assertRaises(chat_completions.ChatError):
            chat_completions.parse({"model": "MiniMax-M4"}, effort="max")
        filtered = chat_completions.parse(
            {"model": "MiniMax-M4", "base_resp": {"status_code": 1026}}, effort="max"
        )
        self.assertEqual((filtered["status"], filtered["usage"]), ("refused", None))

    def test_token_validation_does_not_require_pricing(self):
        api.validate_usage({"input_tokens": 1, "output_tokens": 2})
        for invalid in (
            {"input_tokens": True},
            {"reasoning_tokens": 3},
            {"cached_tokens": 2},
            {"cache_write_tokens": 1, "cache_write_1h_tokens": 2},
        ):
            with self.assertRaises(ValueError):
                api.validate_usage({"input_tokens": 1, "output_tokens": 2, **invalid})
