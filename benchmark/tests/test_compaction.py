"""D054. Run real controller, receipt and recovery paths with synthetic services only."""

import io
import json
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from functools import partial
from pathlib import Path
from unittest.mock import patch

from hlbench import (
    authoring,
    compaction,
    participant,
    protocol,
    records,
    responses,
    review,
    transport,
)
from hlbench import (
    history as evidence,
)
from hlbench.protocol import TOOLS
from hlbench.records import read
from hlbench.suite import RULES

TASK = "Keep the original prompt verbatim.\nNo hidden data.\n"
WINDOW = 100_000
STATEMENT = {
    "approach": "method A",
    "development": "dev fold 3: 0.123",
    "compliance": "counts",
    "limitations": "slow",
}
NOMINATE = {"name": "nominate", "arguments": dict(files=["run.sh"], **STATEMENT)}
SHELL = {"name": "shell", "arguments": {"command": "echo test", "seconds": 0}}
FINISH = {"name": "finish", "arguments": {"snapshot": 1}}


def response(call=None, *, status="completed", text="", count=400, raw=None):
    return {
        "role": "assistant",
        "model": "gpt-6-luna",
        "effort": "max",
        "status": status,
        "text": text,
        "usage": {"input_tokens": count, "output_tokens": 10},
        "raw": dict(tier="default", id="resp_private", secret="PRIVATE", **(raw or {})),
        "calls": [dict(call, id="test")] if call else [],
    }


class ScriptedTools:
    def __init__(self):
        self.config = {"fixture": True}
        self.operations = []

    def call(self, step, op):
        if op["op"] == "start":
            return {"image": "fixture", "manifest_sha256": "known"}
        self.operations.append((step, op["op"]))
        if op["op"] == "shell":
            return {
                "exit": 0,
                "output": "bounded result",
                "usage": {"cpu_s": 2},
                "image": "never-forward",
            }
        if op["op"] == "restore":
            return {
                "restored": op["snapshot"],
                "files_sha256": {"run.sh": "1"},
                "execute_bits": {"run.sh": 0},
            }
        if op["op"] == "nominate":
            return {
                "snapshot": step,
                "files_sha256": {"run.sh": str(step)},
                "execute_bits": {"run.sh": 0},
            }
        raise AssertionError("unknown operation")


class ControllerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.link = ScriptedTools()
        self.requests = []

    def run_controller(self, replies, *, adapter=None, window=WINDOW):
        pending = iter(replies)

        def generate(key, history, tools, limit, save, *, resume, model, effort):
            self.assertEqual((model, effort), ("gpt-6-luna", "max"))
            self.requests.append((list(history), tools, limit))
            item = next(pending)
            if isinstance(item, Exception):
                raise item
            if callable(item):
                return item(save, resume)
            return item

        with (
            patch.object(responses, "generate", side_effect=generate),
            redirect_stdout(io.StringIO()),
        ):
            (self.folder / "prompt.md").write_text(TASK)
            return authoring.develop(
                link=self.link,
                folder=self.folder,
                author_trial="harbor-A",
                intent=dict(
                    scope=dict(id="demo", freeze="test"),
                    model="luna",
                    task="translation",
                    wave=1,
                    window=window,
                ),
                transport=adapter or partial(transport.generate_once, key="fixture"),
            )

    def retry_clock(self):
        clock = self.enterContext(patch("time.time", return_value=100_000.0))

        def advance(seconds):
            clock.return_value += seconds

        self.enterContext(patch("time.sleep", side_effect=advance))
        return advance

    def test_changed_metered_answer_blocks_resume_before_another_request(self):
        with self.assertRaises(authoring.Infrastructure):
            self.run_controller(
                [response(NOMINATE), responses.ProviderError("pause", rejected=True)]
            )
        original = self.folder / "turns/1/call-0/answer.json"
        original.write_bytes(original.read_bytes() + b" ")
        count = len(self.requests)
        with self.assertRaisesRegex(ValueError, "Changed answer"):
            self.run_controller([])
        self.assertEqual(len(self.requests), count)

    def test_poll_backoff_cannot_extend_the_nomination_deadline(self):
        advance = self.retry_clock()

        def disconnect(save, resume):
            save({"id": "resp_private"})
            advance(RULES["time_s"] - 1)
            raise responses.ProviderError("poll_timeout", retryable=True)

        def late_answer(save, resume):
            self.assertEqual(resume, {"id": "resp_private"})
            return response(NOMINATE)

        state = self.run_controller([response(NOMINATE), disconnect, late_answer])
        self.assertEqual(state["wall_s"], RULES["time_s"] + 3)
        self.assertEqual(state["excluded_s"], 0)
        self.assertEqual(state["reason"], "deadline")
        self.assertEqual(state["active"], 1)
        self.assertEqual(self.link.operations, [(1, "nominate")])

    def test_poll_retry_limit_and_operator_pause_both_count(self):
        advance = self.retry_clock()

        def disconnect(save, resume):
            if resume is None:
                save({"id": "resp_private"})
            raise responses.ProviderError("poll_timeout", retryable=True)

        with self.assertRaisesRegex(authoring.Infrastructure, "provider_poll_timeout"):
            self.run_controller([disconnect] * 10)
        advance(30)
        state = self.run_controller([response(NOMINATE), response(FINISH)])
        self.assertEqual(state["retries"], 9)
        self.assertEqual(state["excluded_s"], 0)
        self.assertEqual(state["elapsed_s"], state["wall_s"])

    def test_rejected_request_and_idle_backoff_still_excluded(self):
        advance = self.retry_clock()

        def reject(save, resume):
            advance(2)
            raise responses.ProviderError("rate_limit", 429, retryable=True, rejected=True)

        state = self.run_controller([reject, response(NOMINATE), response(FINISH)])
        self.assertEqual(state["excluded_s"], 6)
        self.assertEqual(state["elapsed_s"], 0)

    def test_pause_drains_job_and_resume_keeps_receipt_and_selection(self):
        advance = self.retry_clock()
        old = self.link.call
        job = {"id": 2, "source_sha256": "frozen", "status": "running", "elapsed_s": 0.25}

        def run(step, op):
            if op.get("background"):
                return {"job_id": step, "source_sha256": "frozen"}
            if op["op"] == "collect":
                if op["stop"]:
                    job.update(
                        status="cancelled",
                        cancelled=True,
                        usage={"cpu_s": 0.5},
                        output="checkpoint",
                        ended=time.time(),
                    )
                return {"receipts": {"2": dict(job)}}
            return old(step, op)

        self.link.call = run
        start = {"name": "shell", "arguments": dict(command="train", background=True, seconds=15)}
        with self.assertRaisesRegex(authoring.Infrastructure, "provider_"):
            self.run_controller(
                [
                    response(NOMINATE),
                    response(start),
                    responses.ProviderError("rate_limit", 429, retryable=True, rejected=True),
                    responses.ProviderError("paused", rejected=True),
                ]
            )
        saved = read(self.folder / "state.json")
        self.assertEqual(saved["background_jobs"]["2"]["status"], "cancelled")
        self.assertEqual(saved["dev_cpu_s"], 0.5)
        advance(30)
        state = self.run_controller([response(FINISH)])
        self.assertEqual(state["excluded_s"], 30)
        self.assertEqual(state["elapsed_s"], 4)  # The job could run during backoff.
        feedback = json.loads(self.requests[-1][0][-1]["results"][0]["output"])
        self.assertEqual(feedback["clock"]["job_notifications"][0]["status"], "cancelled")
        self.assertNotIn("background_job", feedback["clock"])
        self.assertEqual((state["turns"], state["active"], state["dev_cpu_s"]), (3, 1, 0.5))
        self.assertEqual(
            list(review.actions(evidence.History(self.folder, state)))[1]["background"]["status"],
            "cancelled",
        )

    def test_pending_summary_ignores_new_notifications_until_recovered(self):
        self.check_pending_request(summary=True)

    def test_pending_action_ignores_new_notifications_until_recovered(self):
        self.check_pending_request(summary=False)

    def check_pending_request(self, *, summary):
        self.retry_clock()
        old = self.link.call

        def worker(step, op):
            if op.get("background"):
                return {"job_id": step, "source_sha256": "snapshot"}
            if op["op"] == "collect":
                job = dict(id=2, source_sha256="snapshot", status="running", elapsed_s=1)
                if op["stop"]:
                    job.update(status="cancelled", output="stopped", usage={"cpu_s": 1})
                return {"receipts": {"2": job}}
            return old(step, op)

        self.link.call = worker

        def disconnect(save, resume):
            if resume is None:
                save({"id": "resp_pending"})
            raise responses.ProviderError("poll_timeout", retryable=True)

        def recover(save, resume):
            self.assertEqual(resume, {"id": "resp_pending"})
            self.assertEqual(self.requests[2], self.requests[-1])
            return response(text="progress") if summary else response(SHELL)

        start = {"name": "shell", "arguments": dict(command="train", background=True, seconds=60)}
        with self.assertRaisesRegex(authoring.Infrastructure, "provider_poll_timeout"):
            self.run_controller(
                [response(NOMINATE), response(start, count=18500 if summary else 400)]
                + [disconnect] * 10
            )
        state = self.run_controller([recover, response(FINISH)])
        self.assertIn("cancelled", json.dumps(self.requests[-1][0][-1]))
        self.assertEqual((state["active"], state["turns"]), (1, 4))
        self.assertEqual(state["dev_cpu_s"], 1 if summary else 3)
        self.assertEqual(len(state["compactions"]), int(summary))
        self.assertEqual(len(list(self.folder.glob("turns/3/*/intent.json"))), 1)

    def test_terminal_refusal_preserves_nomination_without_zero_usage(self):
        refusal = response(status="refused")
        refusal["usage"] = None
        state = self.run_controller([response(NOMINATE), refusal])
        self.assertEqual(
            (state["status"], state["active"], state["reason"]), ("delivered", 1, "refused")
        )
        self.assertEqual((state["turns"], state["usage"]), (1, {}))
        self.assertEqual(state["unmetered_refusal"]["metered_usage"]["output_tokens"], 10)
        self.assertIsNone(state["unmetered_refusal"]["receipt"]["usage"])
        self.assertEqual(len(list(review.actions(evidence.History(self.folder, state)))), 1)

    def test_two_compactions_after_nomination_and_restore(self):
        # Pending tool feedback alone crosses the threshold on the first turn.
        state = self.run_controller(
            [
                response(NOMINATE, count=18060),
                response(text="summary one"),
                response(SHELL),
                response(
                    {"name": "nominate", "arguments": dict(NOMINATE["arguments"], approach="other")}
                ),
                response({"name": "restore", "arguments": {"snapshot": 1}}, count=19000),
                response(text="summary two"),
                response(FINISH),
            ]
        )
        self.assertEqual([item["step"] for item in state["compactions"]], [2, 6])
        self.assertEqual(state["turns"], 7)
        self.assertEqual(state["active"], 1)
        self.assertEqual(state["reason"], "finished")
        self.assertEqual(
            self.link.operations, [(1, "nominate"), (3, "shell"), (4, "nominate"), (5, "restore")]
        )
        self.assertEqual(len(self.requests), 7)
        self.assertEqual(state["usage"]["output_tokens"], 70)
        self.assertEqual([x["snapshot"] for x in state["milestones"]], [1] * 4)
        self.assertEqual(state["milestones"][-1]["usage"], state["usage"])
        for index in (1, 5):
            history, tools, limit = self.requests[index]
            self.assertEqual((len(history), tools, limit), (1, [], 16384))
            self.assertIn(compaction.SUMMARY_PROMPT, history[0]["text"])
            self.assertNotIn("PRIVATE", str(history))
            self.assertNotIn("never-forward", str(history))
            restarted, tools, limit = self.requests[index + 1]
            self.assertEqual((len(restarted), tools, limit), (1, TOOLS, 65536))
            text = restarted[0]["text"]
            self.assertTrue(text.startswith(TASK))
            body = json.loads(text.splitlines()[-2])
            self.assertEqual(body["controller"]["author_statement"], STATEMENT)
            self.assertEqual(
                body["controller"]["active_source_sha256"],
                state["nominations"]["1"]["source_sha256"],
            )
            clock = json.loads(text.splitlines()[-1])["clock"]
            self.assertEqual(clock["current_nomination"], 1)
            self.assertEqual(clock["turns_left"], 1000 - index - 1)
            self.assertGreater(clock["estimated_context_tokens_used"], 0)
            self.assertNotIn("resp_private", text)
        self.assertIn("summary one", self.requests[5][0][0]["text"])
        self.assertIn("summary two", self.requests[6][0][0]["text"])
        events = list(review.actions(evidence.History(self.folder, state)))
        self.assertEqual([e["step"] for e in events if e["kind"] == "compaction"], [2, 6])
        self.assertNotIn("summary one", str(events))
        self.assertEqual(
            authoring._history(self.folder, dict(state, turns=6), TASK), self.requests[6][0]
        )

    def test_changed_restarted_context_rejected_on_resume(self):
        state = self.run_controller(
            [response(NOMINATE, count=18500), response(text="summary"), response(FINISH)]
        )
        path = self.folder / "turns/2/observation.json"
        receipt = read(path)
        receipt["feedback"]["text"] += "unrecorded advice"
        records.write(path, receipt)
        with self.assertRaisesRegex(authoring.Infrastructure, "changed_compaction_record"):
            authoring._history(self.folder, state, TASK)

    def test_lost_parent_rebuilt_locally(self):
        state = self.run_controller(
            [
                response(NOMINATE),
                responses.ProviderError("previous_response_not_found", 404, rejected=True),
                response(FINISH),
            ]
        )
        self.assertEqual(state["compactions"][0]["mode"], "recovered")
        self.assertEqual(len(self.requests[-1][0]), 1)
        self.assertIn("dev fold 3", self.requests[-1][0][0]["text"])
        self.assertEqual(state["turns"], 2)
        self.assertEqual(self.link.operations, [(1, "nominate")])

    def test_no_free_turn_when_summary_crosses_deadline(self):
        now = [100_000.0]
        normal = partial(transport.generate_once, key="fixture")

        def delayed(*args, **kwargs):
            reply, meta = normal(*args, **kwargs)
            if not kwargs["tools"]:
                now[0] += 10801
                meta.update(ended=now[0], elapsed_s=10801)
            return reply, meta

        with patch("time.time", side_effect=lambda: now[0]):
            state = self.run_controller(
                [response(NOMINATE, count=18500), response(text="summary")], adapter=delayed
            )
        self.assertEqual((state["active"], state["reason"], state["turns"]), (1, "deadline", 2))
        self.assertEqual(len(self.requests), 2)
        self.assertEqual(state["api_s"], 10801)
        self.assertEqual(state["elapsed_s"], 10800)
        self.assertEqual(state["compactions"][0]["usage"]["output_tokens"], 10)
        self.assertEqual(state["milestones"][-1]["snapshot"], 1)

    def test_ambiguous_summary_keeps_incident_and_stops(self):
        with self.assertRaisesRegex(authoring.Infrastructure, "provider_uncertain_post"):
            self.run_controller(
                [response(NOMINATE, count=18500), responses.ProviderError("uncertain_post")]
            )
        self.assertEqual(read(self.folder / "turns/2/call-0/issue.json")["code"], "uncertain_post")
        self.assertEqual(len(self.requests), 2)
        self.assertEqual(read(self.folder / "state.json")["active"], 1)
        self.check_unresolved()

    def test_ambiguous_post_at_deadline_cannot_implicitly_submit(self):
        advance = self.retry_clock()

        def disconnect(save, resume):
            advance(RULES["time_s"])
            raise responses.ProviderError("uncertain_post", retryable=True)

        with self.assertRaisesRegex(authoring.Infrastructure, "provider_uncertain_post"):
            self.run_controller([response(NOMINATE), disconnect])
        advance(1500)
        self.check_unresolved()

    def test_resume_does_not_replace_an_unknown_action_or_grant_pause_credit(self):
        advance = self.retry_clock()
        with self.assertRaisesRegex(authoring.Infrastructure, "provider_uncertain_post"):
            self.run_controller([response(NOMINATE), responses.ProviderError("uncertain_post")])
        advance(1500)
        self.check_unresolved()

    def check_unresolved(self):
        paused = read(self.folder / "state.json")
        self.assertEqual((paused["turns"], paused["retry_index"], paused["excluded_s"]), (1, 0, 0))
        for _ in range(2):
            with self.assertRaisesRegex(authoring.Infrastructure, "reconciliation_required"):
                self.run_controller([response(FINISH)])
            self.assertEqual(read(self.folder / "state.json"), paused)
            self.assertEqual(len(self.requests), 2)
            self.assertEqual(self.link.operations, [(1, "nominate")])

    def test_replaced_poll_handle_cannot_start_another_request(self):
        self.retry_clock()

        def disconnect(save, resume):
            if resume is None:
                save({"id": "resp_pending"})
            raise responses.ProviderError("poll_timeout", retryable=True)

        with self.assertRaisesRegex(authoring.Infrastructure, "provider_poll_timeout"):
            self.run_controller([disconnect] * 10)
        records.write(self.folder / "turns/1/call-0/background.json", {"id": "resp_other"})
        with self.assertRaisesRegex(authoring.Infrastructure, "changed_provider_handle"):
            self.run_controller([response(NOMINATE)])
        self.assertEqual(len(self.requests), 10)

    def test_wrong_file_type_consumes_turn_without_dispatch(self):
        invalid = dict(NOMINATE, arguments=dict(NOMINATE["arguments"], files=["run.sh", None]))
        finish = dict(FINISH, arguments={"snapshot": 2})
        state = self.run_controller([response(invalid), response(NOMINATE), response(finish)])
        self.assertEqual(self.link.operations, [(2, "nominate")])
        self.assertEqual((state["turns"], state["invalid_steps"], state["active"]), (3, 1, 2))

    def test_failed_first_and_later_turns_reuse_last_good_parent(self):
        state = self.run_controller(
            [
                response(SHELL, status="incomplete"),
                response(NOMINATE),
                response(SHELL, status="failed"),
                response({"name": "finish", "arguments": {"snapshot": 2}}),
            ]
        )
        self.assertFalse([item["step"] for item in state["compactions"]])
        self.assertEqual(state["interrupted_steps"], 2)
        self.assertEqual(self.link.operations, [(2, "nominate")])
        self.assertIn("No tool executed", self.requests[1][0][0]["text"])
        history = self.requests[3][0]
        self.assertEqual(len(history), 3)
        self.assertEqual(history[1]["calls"][0]["name"], "nominate")
        output = json.loads(history[-1]["results"][0]["output"])
        self.assertEqual(output["result"]["snapshot"], 2)
        self.assertIn("failed", output["recovery"])
        self.assertEqual(authoring._history(self.folder, dict(state, turns=3), TASK), history)

    def test_failed_summary_is_not_an_action(self):
        state = self.run_controller(
            [response(NOMINATE, count=18500), response(SHELL, text="bad tools"), response(FINISH)]
        )
        self.assertEqual(self.link.operations, [(1, "nominate")])
        self.assertEqual(state["compactions"][0]["mode"], "fallback")
        self.assertIn("dev fold 3", self.requests[2][0][0]["text"])
        self.assertNotIn("bad tools", self.requests[2][0][0]["text"])

    def test_overflow_and_incomplete_summary_never_loop(self):
        state = self.run_controller(
            [
                response(NOMINATE),
                response(
                    SHELL, status="incomplete", raw={"stop_reason": "model_context_window_exceeded"}
                ),
                response(status="incomplete", text="unfinished"),
                response(FINISH),
            ]
        )
        self.assertEqual(self.link.operations, [(1, "nominate")])
        self.assertEqual([item["step"] for item in state["compactions"]], [3])
        self.assertEqual(state["compactions"][0]["cause"], "context_overflow")
        self.assertNotIn("unfinished", self.requests[3][0][0]["text"])
        self.assertIn("No tool executed", self.requests[3][0][0]["text"])
        self.assertEqual(state["turns"], 4)

    def test_rejected_overflow_then_rejected_summary(self):
        error = responses.ProviderError("context_length_exceeded", 400, rejected=True)
        state = self.run_controller([response(NOMINATE), error, error, response(FINISH)])
        self.assertEqual(state["turns"], 2)
        self.assertEqual(len(self.requests), 4)
        self.assertEqual(state["usage"]["output_tokens"], 20)
        self.assertEqual(len(list(self.folder.glob("turns/*/call-*/issue.json"))), 2)
        self.assertEqual(self.requests[2][1], [])
        self.assertEqual(state["compactions"][0]["mode"], "fallback")
        self.assertFalse(state["compactions"][0]["metered"])
        self.assertEqual(state["reason"], "finished")

    def test_fresh_context_rejected_does_not_repeat(self):
        with self.assertRaisesRegex(authoring.Infrastructure, "provider_context_length_exceeded"):
            self.run_controller(
                [
                    response(NOMINATE, count=18500),
                    response(text="summary"),
                    responses.ProviderError("context_length_exceeded", 400, rejected=True),
                ]
            )
        self.assertEqual(len(self.requests), 3)

    def test_last_turn_reserved_for_action(self):
        with patch.dict(RULES, turn_limit=2):
            state = self.run_controller([response(NOMINATE, count=18500), response(FINISH)])
        self.assertEqual(state["turns"], 2)
        self.assertEqual(self.requests[1][1], TOOLS)
        self.assertIn("fallback", self.requests[1][0][0]["text"])
        self.assertEqual(state["reason"], "finished")

    def test_summary_refusal_finishes_with_prior_nomination(self):
        state = self.run_controller([response(NOMINATE, count=18500), response(status="refused")])
        self.assertEqual((state["reason"], state["active"], state["turns"]), ("refused", 1, 2))

    def test_crash_after_summary_does_not_repeat_generation(self):
        with (
            patch.object(authoring, "_rebuild", side_effect=RuntimeError("crash")),
            self.assertRaisesRegex(RuntimeError, "crash"),
        ):
            self.run_controller(
                [response(NOMINATE, count=18500), response(text="persisted summary")]
            )
        self.assertEqual(len(list(self.folder.glob("turns/*/call-*/answer.json"))), 2)
        state = self.run_controller([response(FINISH)])
        self.assertEqual(len(self.requests), 3)
        self.assertIn("persisted summary", self.requests[-1][0][0]["text"])
        self.assertEqual([item["step"] for item in state["compactions"]], [2])
        self.assertEqual(len(list(self.folder.glob("turns/*/call-*/answer.json"))), 3)
        self.assertEqual(self.link.operations, [(1, "nominate")])

    def test_external_summary_same_loop_and_usage(self):
        frames = iter(
            [response(NOMINATE, count=18500), response(text="author summary"), response(FINISH)]
        )
        events = []

        class Pipe:
            def send(self, event, deadline):
                events.append(event)

            def receive(self, deadline):
                raw = next(frames)
                return dict(
                    turn=len(events),
                    model="luna",
                    **{k: raw[k] for k in ("status", "calls", "text", "effort", "usage")},
                )

        state = self.run_controller([], adapter=participant.Transport(Pipe(), "max"))
        self.assertEqual([e["purpose"] for e in events], ["action", "summary", "action"])
        self.assertEqual([e["reset"] for e in events], [True, True, True])
        self.assertEqual((events[1]["tools"], events[1]["limit"]), ([], 16384))
        self.assertEqual(set(events[2]["message"]), {"role", "text"})
        self.assertEqual(state["usage"]["output_tokens"], 30)
        self.assertEqual(state["active"], 1)


class PolicyTests(unittest.TestCase):
    def test_threshold_and_visible_exchange_boundaries(self):
        self.assertEqual(compaction.threshold(1_000_000), 800000)
        self.assertEqual(compaction.threshold(131072), 49152)
        with self.assertRaises(ValueError):
            compaction.threshold(81920)
        answer = response(SHELL)
        history = [{"role": "user", "text": TASK}]
        for value in ["omitted", "X" * 90_000, "last"]:
            history.extend([answer, protocol.feedback(answer, {"output": value}, {})])
        request, memory = compaction.prepare(TASK, history, WINDOW)
        self.assertIn("omitted", request["text"])
        self.assertEqual(len(memory["recent"]), 1)
        self.assertIn("last", memory["recent"][0]["observations"][0])
        self.assertNotIn("PRIVATE", request["text"])

    def test_registered_summary_requests_use_the_roster_and_no_prior_context(self):
        for alias, profile in RULES["models"].items():
            with (
                self.subTest(alias=alias),
                patch("urllib.request.urlopen", side_effect=OSError) as url,
                patch("http.client.HTTPSConnection") as connection,
            ):
                post = connection.return_value.request
                post.side_effect = OSError
                with self.assertRaises(transport.Interrupted):
                    with tempfile.TemporaryDirectory() as tmp:
                        transport.generate_once(
                            "test",
                            1,
                            Path(tmp),
                            alias,
                            [{"role": "user", "text": compaction.SUMMARY_PROMPT}],
                            tools=[],
                            limit=16384,
                            key="fixture",
                        )
                self.assertEqual(url.call_count + post.call_count, 1)
                if url.called:
                    request = url.call_args.args[0]
                    self.assertEqual(request.get_method(), "POST")
                    body = json.loads(request.data)
                else:
                    method, _, encoded, _ = post.call_args.args
                    self.assertEqual(method, "POST")
                    body = json.loads(encoded)
                self.assertFalse(body.get("tools"))
                self.assertFalse(body.get("previous_response_id"))
                self.assertFalse(body.get("previous_interaction_id"))
                self.assertEqual(body["model"], profile["model"])
                self.assertIn("16384", str(body))
                self.assertIn(json.dumps(profile["effort"]), json.dumps(body))

    def test_rejection_requires_positive_context_evidence(self):
        self.assertFalse(compaction.overflow_rejection(io.BytesIO(b"opaque")))
        self.assertFalse(
            compaction.overflow_rejection(io.BytesIO(b'{"error":{"code":"invalid_request"}}'))
        )
        self.assertTrue(
            compaction.overflow_rejection(
                io.BytesIO(b'{"error":{"code":"context_length_exceeded"}}')
            )
        )

    def test_external_summary_limit_applies_to_reasoning(self):
        frame = {
            "turn": 2,
            "model": "mock",
            "effort": "max",
            "status": "completed",
            "calls": [],
            "text": "summary",
            "usage": {"input_tokens": 100, "output_tokens": 16385, "reasoning_tokens": 16384},
        }
        with self.assertRaisesRegex(participant.AdapterError, "invalid_usage"):
            participant.normalize(frame, 2, "mock", "max", limit=16384)


if __name__ == "__main__":
    unittest.main()
