"""Model transport for the ML Classics Harbor agent on the trusted controller.

The caller owns model access. Only the trusted operator may open this pipe.
See examples/participant/README.md for the wire contract and independent replay.
"""

import contextlib
import json
import os
import select
import subprocess
import sys
import time

from .api import validate_usage
from .protocol import TOOLS
from .records import write
from .suite import RULES
from .transport import TimeExpired, receipt


class AdapterError(Exception):
    """Operator or transport fault. Never repeat a generation or execute its tools."""


class Pipe:
    """Deadline-aware JSONL, including stalled readers and partial lines."""

    def __init__(self, reader, writer):
        self.reader, self.writer = reader, writer
        self.buffer = bytearray()

    @staticmethod
    def wait(fd, deadline, *, writing=False):
        left = deadline - time.time()
        if left <= 0:
            raise TimeExpired
        readers, writers, _ = select.select(
            [] if writing else [fd], [fd] if writing else [], [], left
        )
        if not (readers or writers):
            raise TimeExpired

    def send(self, obj, deadline):
        frame = memoryview(json.dumps(obj, allow_nan=False).encode() + b"\n")
        # As in CPython subprocess._communicate, readiness alone does not
        # guarantee a whole pipe write can finish within the time limit.
        blocking = os.get_blocking(self.writer)
        os.set_blocking(self.writer, False)
        try:
            while frame:
                self.wait(self.writer, deadline, writing=True)
                try:
                    frame = frame[os.write(self.writer, frame) :]
                except BlockingIOError:
                    continue
        finally:
            os.set_blocking(self.writer, blocking)

    def receive(self, deadline):
        while b"\n" not in self.buffer:
            self.wait(self.reader, deadline)
            chunk = os.read(self.reader, 65536)
            if not chunk:
                raise AdapterError("disconnected")
            self.buffer.extend(chunk)
            if len(self.buffer) > 8 * 1024**2:
                raise AdapterError("oversized_frame")
        line, _, self.buffer = self.buffer.partition(b"\n")
        try:
            obj = json.loads(line.decode("utf-8"))
            json.dumps(obj, allow_nan=False, ensure_ascii=False).encode("utf-8")
            return obj
        except (ValueError, RecursionError):
            raise AdapterError("invalid_json") from None


def normalize(frame, step, model, effort, *, limit):
    """Check trusted receipts here. Model tool semantics belong to protocol.action."""
    fields = {"turn", "model", "effort", "status", "usage", "calls"}
    if not isinstance(frame, dict) or not fields <= frame.keys() <= fields | {"text"}:
        raise AdapterError("invalid_envelope")
    if (
        type(frame["turn"]) is not int
        or frame["turn"] != step
        or frame["model"] != model
        or frame["effort"] != effort
    ):
        raise AdapterError("identity_mismatch")
    calls = frame["calls"]
    if (
        frame["status"] not in ("completed", "failed", "refused", "incomplete", "context_overflow")
        or not isinstance(frame.get("text", ""), str)
        or not isinstance(calls, list)
        or not all(
            isinstance(c, dict)
            and set(c) == {"id", "name", "arguments"}
            and isinstance(c["id"], str)
            and isinstance(c["name"], str)
            for c in calls
        )
    ):
        raise AdapterError("invalid_response")
    u = frame["usage"]
    if u is None and frame["status"] == "refused" and not calls:
        return dict(
            role="assistant",
            model=model,
            effort=effort,
            status="refused",
            text="",
            calls=[],
            usage=None,
        )
    try:
        validate_usage(u)
    except ValueError:
        raise AdapterError("invalid_usage") from None
    if (
        u.keys()
        - {
            "input_tokens",
            "output_tokens",
            "cached_tokens",
            "cache_write_tokens",
            "reasoning_tokens",
            "context_tokens",
        }
        or not all(type(n) is int and n < 2**63 for n in u.values())
        or u["output_tokens"] > limit
    ):
        raise AdapterError("invalid_usage")
    return dict(
        role="assistant",
        model=model,
        effort=effort,
        status=frame["status"],
        text=frame.get("text", ""),
        calls=calls,
        usage=u,
    )


class Transport:
    """Record one response and its token usage per external generation."""

    def __init__(self, pipe, effort):
        self.pipe, self.effort = pipe, effort

    def __call__(
        self,
        trial,
        step,
        folder,
        model,
        history,
        *,
        deadline,
        tools=TOOLS,
        limit=RULES["generation_limit"],
    ):
        if time.time() >= deadline:
            raise TimeExpired
        started = time.time()
        write(
            folder / "intent.json",
            dict(
                trial=trial,
                model=model,
                step=step,
                limit=limit,
                purpose="action" if tools else "summary",
                started=started,
            ),
        )
        request = dict(
            type="generate",
            turn=step,
            reset=len(history) == 1,
            retry=history[-1].get("retry", False),
            purpose="action" if tools else "summary",
            message={k: v for k, v in history[-1].items() if k in ("role", "text", "results")},
            tools=tools,
            limit=limit,
        )
        try:
            self.pipe.send(request, deadline)
            frame = self.pipe.receive(deadline)
        except OSError:
            raise AdapterError("disconnected") from None
        ended = time.time()
        reply = normalize(frame, step, model, self.effort, limit=limit)
        output = folder / "answer.json"
        write(output, dict(reply=reply, ended=ended))
        return reply, receipt(output, reply, started, ended, verified=False)


@contextlib.contextmanager
def driver(folder, command, effort):
    """The adapter gets only the generation wire, never an environment handle."""
    env = dict(os.environ)
    env.pop("HEURISTICML_ACCOUNTS_FILE", None)
    with (
        (folder / "driver.log").open("xb") as log,
        subprocess.Popen(
            [sys.executable, "-B", "-u", "-m", "hlbench._driver", *command],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=log,
            env=env,
        ) as child,
    ):
        pipe = Pipe(child.stdout.fileno(), child.stdin.fileno())
        try:
            yield Transport(pipe, effort)
            with contextlib.suppress(OSError, TimeExpired):
                pipe.send(dict(type="end"), time.time() + 5)
        finally:
            child.stdin.close()
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                child.kill()
