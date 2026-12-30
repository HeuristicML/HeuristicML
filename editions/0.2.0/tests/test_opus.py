"""Offline Anthropic Messages fixtures. No credentials or live calls."""

import io
import json
import unittest
from unittest.mock import patch

from hlbench import opus
from hlbench.agent import TOOLS


USER = {"role": "user", "text": "Synthetic check"}
USAGE = dict(
    input_tokens=2,
    cache_creation_input_tokens=232,
    cache_read_input_tokens=1557,
    output_tokens=1,
    service_tier="standard",
    speed="standard",
    inference_geo="global",
)


def block(index, initial, *deltas):
    return [
        dict(type="content_block_start", index=index, content_block=initial),
        *(dict(type="content_block_delta", index=index, delta=d) for d in deltas),
        dict(type="content_block_stop", index=index),
    ]


def call(index=0, fragment='ping","seconds":5}'):
    return block(
        index,
        dict(type="tool_use", name="shell", id="call", input={}, caller={"type": "direct"}),
        dict(type="input_json_delta", partial_json='{"command":"echo '),
        dict(type="input_json_delta", partial_json=fragment),
    )


def response(events=(), reason="end_turn", usage=USAGE, status=200, stop=True):
    stream = [
        dict(type="message_start", message=dict(id="msg", model=opus.MODEL, usage=usage)),
        dict(type="ping"),
        *events,
    ]
    if reason:
        stream.append(
            dict(
                type="message_delta",
                delta=dict(stop_reason=reason),
                usage=dict(output_tokens=329, output_tokens_details=dict(thinking_tokens=325)),
            )
        )
    if stop:
        stream.append(dict(type="message_stop"))
    payload = "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in stream)
    result = io.BytesIO(payload.encode())
    result.status = status
    result.getheader = {}.get
    return result


class OpusTests(unittest.TestCase):
    def setUp(self):
        connection = patch.object(opus.http.client, "HTTPSConnection")
        self.conn = connection.start().return_value
        self.addCleanup(connection.stop)

    def generate(self, stream, history=None, limit=65536):
        self.conn.getresponse.return_value = stream
        return opus.generate("fixture", history or [USER], TOOLS, limit, self.fail)

    def sent(self):
        request = self.conn.request.call_args.args
        self.assertEqual(request[:2], ("POST", "/v1/messages"))
        return json.loads(request[2])

    def test_serial_continuation_and_cache_receipt(self):
        thinking = block(
            0,
            dict(type="thinking", thinking=""),
            dict(type="thinking_delta", thinking=""),
            dict(type="signature_delta", signature="opaque"),
        )
        first = self.generate(response(thinking + call(1), "tool_use"))
        self.assertEqual(first["status"], "completed")
        self.assertEqual(
            first["calls"],
            [dict(id="call", name="shell", arguments=dict(command="echo ping", seconds=5))],
        )
        self.assertEqual(first["text"], "")
        self.assertEqual(
            first["usage"],
            dict(
                input_tokens=1791,
                cached_tokens=1557,
                cache_write_tokens=232,
                output_tokens=329,
                reasoning_tokens=325,
            ),
        )
        self.assertEqual(opus.price(first["usage"]), 0.0080594)
        body = self.sent()
        self.assertEqual(body["model"], "claude-opus-5-6")
        self.assertEqual(body["max_tokens"], 65536)
        self.assertTrue(body["stream"])
        self.assertEqual(body["cache_control"], {"type": "ephemeral", "ttl": "5m"})
        self.assertEqual(body["tool_choice"], {"type": "auto", "disable_parallel_tool_use": True})
        self.assertEqual(body["thinking"], {"type": "adaptive", "display": "omitted"})
        self.assertEqual(body["output_config"], {"effort": "max"})
        self.assertEqual(body["tools"][0]["input_schema"], TOOLS[0]["parameters"])
        self.assertTrue(body["tools"][0]["strict"])
        self.assertEqual(body["service_tier"], "standard_only")
        self.assertEqual(body["inference_geo"], "global")
        output = '{"exit":0}'
        history = [
            USER,
            first,
            dict(role="tool", results=[dict(id="call", name="shell", output=output)]),
        ]
        text = block(0, dict(type="text", text=""), dict(type="text_delta", text="pong"))
        second = self.generate(response(text), json.loads(json.dumps(history)))
        self.assertEqual(second["text"], "pong")
        messages = self.sent()["messages"]
        self.assertEqual(
            messages[1]["content"][0], dict(type="thinking", thinking="", signature="opaque")
        )
        self.assertEqual(messages[1]["content"], first["raw"]["content"])
        self.assertEqual(
            messages[2],
            dict(
                role="user", content=[dict(type="tool_result", tool_use_id="call", content=output)]
            ),
        )
        history[-1]["results"][0]["id"] = "different"
        self.conn.request.reset_mock()
        with self.assertRaises(opus.OpusError):
            self.generate(response(), history)
        self.conn.request.assert_not_called()

    def test_billed_failures_never_dispatch_tools(self):
        for stream, status in [
            (response(call(), "max_tokens"), "incomplete"),
            (response(call(), "model_context_window_exceeded"), "incomplete"),
            (response(call(), "refusal"), "refused"),
            (response(call(), "schema_enforcement_failed"), "failed"),
            (response(call(), "tool_use", stop=False), "failed"),
            (response(call() + call(1), "tool_use"), "failed"),
            (response(call(fragment=""), "tool_use"), "failed"),
            (response(call(fragment='ping","seconds":NaN}'), "tool_use"), "failed"),
            (response(call(), "end_turn"), "failed"),
            (response(call(), "tool_use", dict(USAGE, service_tier="priority")), "failed"),
        ]:
            with self.subTest(status=status):
                result = self.generate(stream)
                self.assertEqual(result["status"], status)
                self.assertEqual(result["calls"], [])
                self.assertEqual(opus.price(result["usage"]), 0.0080594)

    def test_interruption_keeps_reservation(self):
        for stream in [
            response(call(), reason=None, stop=False),
            response([dict(type="error", error=dict(message="private"))], reason=None),
            response(usage=dict(USAGE, input_tokens=-1)),
        ]:
            with self.assertRaises(opus.OpusError) as err:
                self.generate(stream)
            self.assertFalse(err.exception.unbilled)
            self.assertNotIn("private", str(err.exception))

    def test_http_errors_no_redirects_or_retries(self):
        for status, retry, unbilled in [
            (400, False, True),
            (429, True, True),
            (307, False, False),
            (529, True, False),
        ]:
            self.conn.request.reset_mock()
            with self.assertRaises(opus.OpusError) as err:
                self.generate(response(status=status))
            self.conn.request.assert_called_once()
            e = err.exception
            self.assertEqual((e.http, e.retryable, e.unbilled), (status, retry, unbilled))
        self.conn.request.side_effect = TimeoutError("private")
        with self.assertRaises(opus.OpusError) as err:
            self.generate(response())
        self.assertFalse(err.exception.unbilled)
        self.assertNotIn("private", str(err.exception))

    def test_stop_at_spend_cap(self):
        code = "enforced_spend_limit_reached"
        body = {"error": {"message": "private", "details": {"error_code": code}}}
        stream = io.BytesIO(json.dumps(body).encode())
        stream.status = 429
        stream.getheader = {}.get
        with self.assertRaises(opus.OpusError) as err:
            self.generate(stream)
        self.assertEqual(err.exception.code, code)
        self.assertFalse(err.exception.retryable)
        self.assertTrue(err.exception.unbilled)

    def test_budget_and_limits(self):
        self.assertEqual(opus.price(dict(input_tokens=1_000_000, output_tokens=65536)), 6.31072)
        self.assertEqual(
            opus.price(dict(input_tokens=1_000_000, output_tokens=0, cached_tokens=1_000_000)), 0.2
        )
        for changes in (
            dict(cache_write_tokens=2),
            dict(cached_tokens=-1),
            dict(reasoning_tokens=2),
        ):
            with self.assertRaises(ValueError):
                opus.price(dict(input_tokens=1, output_tokens=1, **changes))
        with self.assertRaises(opus.OpusError) as err:
            self.generate(response(), limit=65537)
        self.assertTrue(err.exception.unbilled)
        self.conn.request.assert_not_called()
