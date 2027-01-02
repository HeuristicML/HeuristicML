"""Exercise real adapter and recovery paths with local Responses and Interactions wires."""

import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from hlbench import interactions, records, responses, transport


def event(kind, **fields):
    key = "event_type" if kind.startswith("interaction.") else "type"
    return b"data: " + json.dumps({key: kind, **fields}).encode() + b"\r\n\r\n"


def wire(data):
    stream = isinstance(data, bytes)
    response = io.BytesIO(data if stream else json.dumps(data).encode())
    response.headers = {
        "Content-Type": "text/event-stream; charset=utf-8" if stream else "application/json"
    }
    return response


class Completion(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.urlopen = self.enterContext(patch("urllib.request.urlopen"))
        self.sleep = self.enterContext(
            patch("time.sleep", side_effect=AssertionError("unexpected polling"))
        )
        self.final = dict(
            status="completed",
            model="gpt-6-luna",
            id="resp_123",
            service_tier="default",
            reasoning={"effort": "max"},
            usage={"input_tokens": 9, "output_tokens": 2},
            output=[
                dict(type="function_call", name="finish", call_id="c1", arguments='{"snapshot":1}')
            ],
        )
        self.start = event(
            "response.created", response={"id": self.final["id"], "status": "queued"}
        )

    def turn(self, model="luna"):
        reply, _ = transport.generate_once(
            "probe", 1, self.folder, model, [dict(role="user", text="test")], key="local-only"
        )
        return reply

    def test_responses_terminal_event_needs_no_get(self):
        finish = event("response.completed", response=self.final)
        self.urlopen.return_value = wire(b": heartbeat\r\n\r\n" + self.start + finish)
        reply = self.turn()
        self.assertEqual(reply, responses.parse(self.final))
        self.assertEqual(self.turn(), reply)
        self.urlopen.assert_called_once()
        body = json.loads(self.urlopen.call_args.args[0].data)
        self.assertTrue(body["stream"] and body["background"] and body["store"])

    def test_gemini_gets_authoritative_steps_once_after_completion(self):
        ident = "int_123"
        created = event("interaction.created", interaction={"id": ident})
        done = event(
            "interaction.completed", interaction={"id": ident, "status": "requires_action"}
        )
        result = dict(
            id=ident,
            status="requires_action",
            model="gemini-helium",
            usage=dict(total_input_tokens=7, total_output_tokens=4),
            steps=[dict(type="function_call", name="finish", id="c1", arguments={"snapshot": 1})],
        )
        self.urlopen.side_effect = [wire(created + done), wire(result)]
        self.assertEqual(
            self.turn("helium"),
            interactions._result(result, 65536, effort="xhigh", context_window=1048576),
        )
        post, get = (c.args[0] for c in self.urlopen.call_args_list)
        self.assertTrue(json.loads(post.data)["stream"])
        self.assertEqual(
            (post.get_method(), get.get_method(), get.full_url),
            ("POST", "GET", interactions.BASE + "/" + ident),
        )

    def test_handle_is_durable_before_the_next_event(self):
        def drop():
            yield from self.start.splitlines(keepends=True)
            self.assertEqual(records.read(self.folder / "background.json"), {"id": "resp_123"})
            raise ConnectionResetError()

        class Disconnect(io.BytesIO):
            headers = {"Content-Type": "text/event-stream"}

            def __iter__(self):
                return drop()

        self.urlopen.side_effect = [Disconnect(), wire(self.final)]
        self.assertEqual(self.turn(), responses.parse(self.final))
        self.assertEqual(
            [c.args[0].get_method() for c in self.urlopen.call_args_list], ["POST", "GET"]
        )

    def test_drop_after_handle_recovers_original_without_partial_tool(self):
        # Incomplete deltas and a truncated terminal event never reach the controller.
        partial = event("response.function_call_arguments.delta", delta="partial")
        self.urlopen.side_effect = [
            wire(self.start + partial + b'data: {"type":"response.completed"'),
            TimeoutError(),
            wire(self.final),
        ]
        with self.assertRaises(transport.Interrupted) as failure:
            self.turn()
        self.assertTrue(failure.exception.issue["disposition"] == "poll")
        self.assertEqual(records.read(self.folder / "background.json"), {"id": self.final["id"]})
        self.assertFalse((self.folder / "answer.json").exists())
        self.assertEqual(self.turn(), responses.parse(self.final))
        self.assertEqual(
            [c.args[0].get_method() for c in self.urlopen.call_args_list], ["POST", "GET", "GET"]
        )

    def test_drop_before_handle_never_reposts(self):
        self.urlopen.return_value = wire(b": interrupted\n\n")
        for _ in range(2):
            with self.assertRaises(transport.Interrupted) as failure:
                self.turn()
            self.assertFalse(failure.exception.issue["disposition"] == "poll")
        self.urlopen.assert_called_once()

    def test_mismatched_id_stops_before_execution(self):
        self.urlopen.return_value = wire(
            self.start + event("response.completed", response=dict(self.final, id="resp_456"))
        )
        with self.assertRaises(transport.Interrupted):
            self.turn()
        self.assertFalse((self.folder / "answer.json").exists())

    def test_queued_json_fallback_and_get_retry_keep_same_handle(self):
        queued = dict(status="queued", id="resp_123")
        self.urlopen.side_effect = [wire(queued), wire(queued), wire(self.final)]
        self.sleep.side_effect = None
        self.assertEqual(self.turn(), responses.parse(self.final))
        self.sleep.assert_called_once_with(1.0)
        self.assertEqual(
            [c.args[0].get_method() for c in self.urlopen.call_args_list], ["POST", "GET", "GET"]
        )
