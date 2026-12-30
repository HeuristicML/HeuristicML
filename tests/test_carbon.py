"""Offline Interactions fixtures. All I/O is intercepted before generation."""

import io
import json
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from hlbench import carbon
from hlbench.agent import TOOLS


PROMPT = [{"role": "user", "text": "Test the clock."}]
CALL = dict(
    type="function_call", id="call_1", name="shell", arguments=dict(command="date", seconds=10)
)
THOUGHT = dict(
    type="thought", signature="opaque-signature", summary=[dict(type="text", text="hidden")]
)
USAGE = dict(
    total_input_tokens=6500,
    total_cached_tokens=4100,
    total_thought_tokens=200,
    total_output_tokens=35,
    total_tokens=6735,
)
CONFIG = dict(thinking_level="high", max_output_tokens=65536)


def response(**fields):
    body = dict(
        id="interaction_1",
        model="gemini-4-carbon",
        status="requires_action",
        service_tier="standard",
        usage=USAGE,
        generation_config=CONFIG,
        steps=[THOUGHT, CALL],
    )
    return io.BytesIO(json.dumps({**body, **fields}).encode())


def rejected(status, message=b""):
    return HTTPError(carbon.BASE, status, "error", {}, io.BytesIO(message))


class CarbonTests(unittest.TestCase):
    def setUp(self):
        transport = patch("hlbench.carbon.request.urlopen")
        self.send = transport.start()
        self.addCleanup(transport.stop)
        sleep = patch("hlbench.carbon.time.sleep")
        sleep.start()
        self.addCleanup(sleep.stop)
        self.saved = []

    def generate(self, history=PROMPT, resume=None, limit=65536):
        return carbon.generate("fixture", history, TOOLS, limit, self.saved.append, resume)

    def requests(self):
        return [args[0][0] for args in self.send.call_args_list]

    def test_background_loop_and_opaque_state(self):
        feedback = '{"exit":0,"remaining":7200}'
        tool = dict(role="tool", results=[dict(id=CALL["id"], name="shell", output=feedback)])
        expected = dict(
            type="function_result",
            call_id="call_1",
            name="shell",
            result=[dict(type="text", text=feedback)],
        )
        output = dict(type="model_output", content=[dict(type="text", text="ok")])
        self.send.side_effect = [
            response(status="queued", usage=None),
            response(status="in_progress", usage=None),
            response(),
            response(
                id="interaction_2",
                status="completed",
                steps=[THOUGHT, CALL, expected, THOUGHT, output],
            ),
        ]
        first = self.generate()
        second = self.generate(PROMPT + [first, tool])
        self.assertEqual(self.saved, [dict(id="interaction_1"), dict(id="interaction_2")])
        self.assertEqual(
            first["calls"], [dict(id="call_1", name="shell", arguments=CALL["arguments"])]
        )
        self.assertEqual((first["status"], first["text"]), ("completed", ""))
        self.assertEqual((second["calls"], second["text"]), ([], "ok"))
        self.assertNotIn("opaque-signature", json.dumps(first))
        self.assertNotIn("hidden", json.dumps(second))
        reqs = self.requests()
        self.assertEqual([r.get_method() for r in reqs], ["POST", "GET", "GET", "POST"])
        one, two = [json.loads(r.data) for r in (reqs[0], reqs[-1])]
        self.assertEqual(one["model"], carbon.MODEL)
        self.assertEqual(one["generation_config"], CONFIG)
        self.assertEqual(one["service_tier"], "standard")
        self.assertTrue(one["background"] and one["store"])
        self.assertNotIn("previous_interaction_id", one)
        self.assertNotIn("strict", one["tools"][0])
        self.assertEqual(one["tools"][0]["parameters"], TOOLS[0]["parameters"])
        self.assertEqual(two["previous_interaction_id"], "interaction_1")
        self.assertEqual(two["input"], [expected])
        self.assertEqual(
            first["usage"],
            dict(
                input_tokens=6500,
                cached_tokens=4100,
                cache_write_tokens=0,
                output_tokens=235,
                reasoning_tokens=200,
                context_tokens=6735,
            ),
        )
        self.assertEqual(carbon.price(first["usage"]), 0.01512)
        self.assertEqual(carbon.price(dict(input_tokens=300000, output_tokens=65536)), 2.51072)

    def test_recovery_never_reposts(self):
        self.send.side_effect = [rejected(503), TimeoutError(), response()]
        result = self.generate(resume=dict(id="interaction_1"))
        self.assertEqual(result["status"], "completed")
        self.assertFalse(self.saved)
        for req in self.requests():
            self.assertEqual(req.get_method(), "GET")
            self.assertEqual(req.full_url, carbon.BASE + "/interaction_1")

    def test_bounded_poll_and_uncertain_post(self):
        self.send.side_effect = TimeoutError("fixture")
        with self.assertRaises(carbon.CarbonError) as post:
            self.generate()
        self.assertFalse(post.exception.retryable or post.exception.unbilled)
        self.assertNotIn("fixture", str(post.exception))
        with self.assertRaises(carbon.CarbonError) as poll:
            self.generate(resume=dict(id="interaction_1"))
        self.assertTrue(poll.exception.retryable)
        self.assertFalse(poll.exception.unbilled)
        self.assertEqual(len(self.requests()), 2 + carbon.POLL_RETRIES)

    def test_zero_quota_and_rejected_poll(self):
        self.send.side_effect = [
            rejected(429, b"limit: 0 input tokens per minute on Free Tier"),
            rejected(429),
            rejected(403),
        ]
        with self.assertRaises(carbon.CarbonError) as blocked:
            self.generate()
        self.assertEqual(blocked.exception.code, "no_paid_quota")
        self.assertTrue(blocked.exception.unbilled)
        self.assertFalse(blocked.exception.retryable)
        with self.assertRaises(carbon.CarbonError) as busy:
            self.generate()
        self.assertTrue(busy.exception.retryable and busy.exception.unbilled)
        with self.assertRaises(carbon.CarbonError) as poll:
            self.generate(resume=dict(id="interaction_1"))
        self.assertEqual(poll.exception.http, 403)
        self.assertFalse(poll.exception.unbilled)

    def test_billed_terminal_errors_suppress_calls(self):
        for fields, expected in [
            (dict(status="failed", errors=[dict(code="INTERNAL", message="hidden")]), "failed"),
            (dict(status="failed", errors=[dict(code=[])]), "failed"),
            (dict(status="failed", errors=[dict(code="SAFETY")]), "refused"),
            (dict(status="incomplete"), "incomplete"),
            (dict(service_tier="priority"), "failed"),
            (dict(generation_config=dict(CONFIG, thinking_level="medium")), "failed"),
            (dict(steps=[dict(CALL, arguments="broken")]), "failed"),
            (dict(steps=[CALL, CALL]), "failed"),
            (dict(status="requires_continuation"), "failed"),
        ]:
            with self.subTest(fields=fields):
                self.send.return_value = response(**fields)
                result = self.generate()
                self.assertEqual((result["status"], result["calls"]), (expected, []))
                self.assertGreater(carbon.price(result["usage"]), 0)

    def test_citations_stay_private_and_exclude_thoughts(self):
        note = dict(type="url_citation", url="https://example.org", start_index=0, end_index=2)
        license_info = dict(license="Apache-2.0")
        self.send.return_value = response(
            steps=[
                dict(THOUGHT, citations=["hidden"]),
                dict(
                    type="model_output", content=[dict(type="text", text="ok", annotations=[note])]
                ),
                dict(CALL, citation_metadata=license_info),
            ]
        )
        result = self.generate()
        self.assertEqual(
            result["raw"]["citations"],
            [
                dict(step=1, part=0, annotations=[note]),
                dict(step=2, citation_metadata=license_info),
            ],
        )
        self.assertEqual(result["text"], "ok")
        self.assertNotIn("hidden", json.dumps(result))

    def test_controller_receives_all_parallel_calls(self):
        self.send.return_value = response(steps=[THOUGHT, CALL, dict(CALL, id="call_2")])
        self.assertEqual([c["id"] for c in self.generate()["calls"]], ["call_1", "call_2"])

    def test_thought_only_incomplete_and_user_feedback(self):
        incomplete = dict(total_input_tokens=40, total_thought_tokens=65536, total_tokens=65576)
        self.send.side_effect = [
            response(status="incomplete", steps=[THOUGHT], usage=incomplete),
            response(id="interaction_2"),
        ]
        first = self.generate()
        self.assertEqual(first["usage"]["output_tokens"], 65536)
        self.assertEqual(first["calls"], [])
        self.generate(PROMPT + [first, dict(role="user", text="continue")])
        body = json.loads(self.requests()[-1].data)
        self.assertEqual(body["input"], "continue")
        self.assertNotIn("continuation_token", body)

    def test_invalid_or_ambiguous_accounting(self):
        for usage in [
            None,
            {},
            dict(USAGE, total_cached_tokens=6501),
            dict(USAGE, total_thought_tokens=-5),
            dict(USAGE, total_tokens=99),
        ]:
            self.send.return_value = response(usage=usage)
            with self.assertRaises(carbon.CarbonError) as err:
                self.generate()
            self.assertFalse(err.exception.unbilled)
        for count in (-1, True, 1.5, 11):
            with self.assertRaises(ValueError):
                carbon.price(dict(input_tokens=10, cached_tokens=count, output_tokens=1))

    def test_local_rejection(self):
        for kwargs in [
            dict(limit=65537),
            dict(limit=0),
            dict(
                history=PROMPT
                + [
                    dict(role="assistant", raw=dict(id="foo"), calls=[CALL]),
                    dict(role="tool", results=[]),
                ]
            ),
        ]:
            with self.assertRaises(carbon.CarbonError) as err:
                self.generate(**kwargs)
            self.assertTrue(err.exception.unbilled)
        self.send.assert_not_called()
