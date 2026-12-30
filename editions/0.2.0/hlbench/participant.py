"""Run one ML Classics attempt over local JSON Lines on a trusted Docker host.

The caller owns model access. Only the trusted operator may open this pipe.
See examples/participant/README.md for the wire contract and independent replay.
"""

import argparse
import contextlib
import hashlib
import json
import os
import select
import shutil
import subprocess
import sys
import time
from pathlib import Path
from uuid import uuid4

from . import box, classics, judge
from .funding import Account, Book, money
from .protocol import RULES, TOOLS, digest, prompt
from .transport import TimeExpired, read, write


class AdapterError(Exception):
    """Operator or transport fault. Never repeat a generation or execute its tools."""

    def __init__(self, reason, *, unreserved_usd=0):
        super().__init__(reason)
        self.unreserved_usd = unreserved_usd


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


def normalize(frame, step, model, effort):
    """Check trusted receipts here. Model tool semantics belong to protocol.action."""
    fields = {"turn", "model", "effort", "status", "usage", "usd", "calls"}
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
        frame["status"] not in ("completed", "failed", "refused", "incomplete")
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
    if (
        not isinstance(u, dict)
        or not {"input_tokens", "output_tokens"}
        <= u.keys()
        <= {
            "input_tokens",
            "output_tokens",
            "cached_tokens",
            "cache_write_tokens",
            "reasoning_tokens",
            "context_tokens",
        }
        or not all(type(n) is int and 0 <= n < 2**63 for n in u.values())
        or u.get("cached_tokens", 0) + u.get("cache_write_tokens", 0) > u["input_tokens"]
        or u.get("reasoning_tokens", 0) > u["output_tokens"]
        or u["output_tokens"] > RULES["generation_limit"]
        or type(frame["usd"]) not in (int, float)
        or not 0 <= frame["usd"] <= 10**10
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
    """One request per metered reply, with a local hold for authorized paid calls."""

    def __init__(self, pipe, effort, reserve):
        self.pipe, self.effort, self.reserve = pipe, effort, reserve

    def __call__(self, book, account, trial, step, folder, model, history, *, deadline):
        if time.time() >= deadline:
            raise TimeExpired
        txn = uuid4().hex
        started = time.time()
        write(
            folder / "intent.json",
            dict(
                txn=txn,
                step=step,
                started=started,
                reserved_usd=self.reserve,
            ),
        )
        if self.reserve:
            book.reserve(account, trial, step, self.reserve, txn=txn)
        request = dict(
            type="generate",
            turn=step,
            reset=len(history) == 1,
            message=history[-1],
            tools=TOOLS,
            limit=RULES["generation_limit"],
        )
        try:
            self.pipe.send(request, deadline)
            frame = self.pipe.receive(deadline)
        except OSError:
            raise AdapterError("disconnected") from None
        ended = time.time()
        reply = normalize(frame, step, model, self.effort)
        output = folder / "answer.json"
        write(output, dict(reply=reply, ended=ended, usd=frame["usd"]))
        meta = dict(
            txn=txn,
            model=model,
            effort=self.effort,
            status=reply["status"],
            verified=False,
            usage=reply["usage"],
            usd=frame["usd"],
            answer_sha256=box.sha(output),
            elapsed_s=round(ended - started, 3),
            ended=ended,
        )
        if self.reserve:
            try:
                book.settle(txn, frame["usd"], reply["status"], meta)
            except RuntimeError:
                raise AdapterError("charge_exceeded_reservation") from None
        elif frame["usd"]:
            raise AdapterError("unexpected_charge", unreserved_usd=frame["usd"])
        return reply, meta


def synthetic(data, image):
    """Build only our tiny fixture in a new output directory. No supplied data allowed."""
    for split in ("train", "dev", "test", "private"):
        (data / split).mkdir(parents=True)
    for split, de, en in [
        (
            "train",
            "eins zwei drei vier\nfünf sechs sieben acht",
            "one two three four\nfive six seven eight",
        ),
        ("dev", "zwei fünf drei sechs", "two five three six"),
        (
            "test",
            "vier drei zwei eins\nsechs sieben eins acht",
            "four three two one\nsix seven one eight",
        ),
    ]:
        labels = "private" if split == "test" else split
        (data / split / "source.de").write_text(de + "\n", encoding="utf-8")
        (data / labels / "reference.en").write_text(en + "\n", encoding="utf-8")
    write(data / "manifest.json", dict(synthetic=True, sha256=box.tree(data)))
    return dict(
        synthetic=True,
        image_id=box.image_id(image or box.IMAGE),
        manifest_sha256=box.sha(data / "manifest.json"),
    )


def export(out, workspace, state):
    """Select only the controller's final immutable source, never the mutable work tree."""
    step = state["active"]
    path = workspace / "snapshots" / str(step)
    expected = state["nominations"][str(step)]["files_sha256"]
    if (
        read(path / "submission.json")["files_sha256"] != expected
        or box.tree(path / "solution") != expected
    ):
        raise classics.Infrastructure("snapshot_changed")
    observation = out / "turns" / str(step)
    label = read(observation / "observation.json")["generation"]
    statement = read(observation / label / "answer.json")["reply"]["calls"][0]["arguments"]
    shutil.copytree(path / "solution", out / "solution")
    if box.tree(out / "solution") != expected:
        raise classics.Infrastructure("source_changed")
    write(
        out / "submission.json",
        dict(
            trial=state["id"],
            task=state["task"],
            turn=step,
            statement=statement,
            files_sha256=expected,
            source_sha256=digest(expected),
            freeze=state["freeze"],
        ),
    )


def run(args, pipe):
    out = args.out.resolve()
    data = args.data.resolve() if args.data else out / "fixture"
    if args.data and (out.is_relative_to(data) or data.is_relative_to(out)):
        raise ValueError("Keep results separate from the dataset")
    out.mkdir(parents=True, mode=0o700)
    task = args.task
    message = prompt(task)
    if args.synthetic:
        fp = synthetic(data, args.image)
        message += (
            "\nSynthetic demonstration only. Two training, one development and two test segments.\n"
        )
    else:
        fp = judge.fingerprint(task, data, args.image)
        if task == "vision" and fp["vision_order"] != "new":
            raise ValueError("Prepare fresh Flickr8k permutations")
    trial = ("synthetic-" if args.synthetic else "external-") + uuid4().hex
    freeze = dict(
        interface="jsonl-v1",
        files=classics.identity(),
        bridge_sha256=box.sha(__file__),
        task=task,
        data=fp,
        rules=RULES,
        tools=TOOLS,
        model=args.model,
        effort=args.effort,
        provider=args.provider,
        verified=False,
        budget_usd=args.budget_usd,
        reserve_usd=args.reserve_usd,
        prompt_sha256=hashlib.sha256(message.encode()).hexdigest(),
    )
    write(out / "freeze.json", freeze)
    write(out / "fingerprint.json", fp)
    link = classics.Link(None, None, out / "sandbox", data, trial, task, fp["image_id"])
    book = Book(out)
    account = Account("EXTERNAL", "EXTERNAL", money(args.budget_usd), "")
    # The frozen controller binds its transport at module scope. This CLI owns
    # a dedicated process. Substitute only that port and preserve develop(),
    # including its clocks, recovery rules, private traces and selection logic.
    previous = classics.funded_once
    classics.funded_once = Transport(pipe, args.effort, args.reserve_usd)
    try:
        with contextlib.redirect_stdout(sys.stderr):
            state = classics.develop(
                link=link,
                book=book,
                acct=account,
                folder=out,
                trial=trial,
                model=args.model,
                task=task,
                wave=None,
                config_hash=digest(freeze),
                fp=fp,
                message=message,
            )
    except AdapterError as exc:
        state = read(out / "state.json")
        classics.finish(state, str(exc), book.rows(trial))
        if exc.unreserved_usd:
            state["unreserved_usd"] = exc.unreserved_usd
            state["usd"] += exc.unreserved_usd
        state["status"] = "interrupted"
        write(out / "state.json", state)
    finally:
        classics.funded_once = previous
    if state["active"]:
        export(out, out / "sandbox" / trial, state)
    event = dict(
        type="end",
        status=state["status"],
        reason=state["reason"],
        turns=state["turns"],
        snapshot=state["active"],
    )
    with contextlib.suppress(OSError, TimeExpired):
        pipe.send(event, time.time() + 5)
    return state


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("task", choices=RULES["tasks"])
    choice = cli.add_mutually_exclusive_group(required=True)
    choice.add_argument("--data", type=Path, help="Prepared pilot dataset on the trusted host")
    choice.add_argument(
        "--synthetic", action="store_true", help="Generate a tiny translation fixture"
    )
    cli.add_argument("--out", type=Path, required=True, help="New private attempt directory")
    cli.add_argument("--image", help="Locally available Docker image")
    for k in ("provider", "model", "effort"):
        cli.add_argument("--" + k, required=True)
    cli.add_argument(
        "--budget-usd", type=float, default=0, help="Total authorized for this attempt"
    )
    cli.add_argument("--reserve-usd", type=float, default=0, help="Worst-case charge per response")
    args = cli.parse_args()
    if args.synthetic and args.task != "translation":
        cli.error("--synthetic is translation only")
    if not all(v.strip() for v in (args.provider, args.model, args.effort)):
        cli.error("Supply provider, served model and effort")
    if not (0 <= args.reserve_usd <= args.budget_usd <= 10**10) or bool(args.budget_usd) != bool(
        args.reserve_usd
    ):
        cli.error("Require 0 < reserve <= budget for paid calls, or omit both for free calls")
    if args.image and args.image.startswith("-"):
        cli.error("Invalid image")
    os.umask(0o077)
    try:
        state = run(args, Pipe(sys.stdin.fileno(), sys.stdout.fileno()))
    except (
        ValueError,
        RuntimeError,
        OSError,
        subprocess.SubprocessError,
        classics.Infrastructure,
    ) as exc:
        cli.error(str(exc))
    if state["status"] == "interrupted" or state["reason"] == "funding_interrupted":
        sys.exit(2)


if __name__ == "__main__":
    main()
