"""Probe model tool continuation without running model code."""

import fcntl
import re
import secrets

from . import resources, submission
from .compaction import threshold
from .protocol import clock_info, feedback
from .providers import api_key, verified
from .records import digest, read, write
from .suite import RULES
from .transport import Interrupted, generate_once


def probe(campaign, conf, model, key):
    """One two-turn check per frozen model. Neither tool invokes a shell."""
    folder = campaign / "preflight" / model
    folder.mkdir(parents=True, mode=0o700, exist_ok=True)
    trial = "smoke-" + model
    binding = dict(freeze=digest(conf), model=model)
    with (folder / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        record = folder / "verified.json"
        if record.exists() and read(record)["binding"] == binding:
            require_probe(campaign, conf, model)
            return read(record)
        run = folder / secrets.token_hex(8)
        history = [
            dict(
                role="user",
                text=(
                    "Synthetic interface check. Call shell exactly once with command 'echo ready' "
                    "and seconds 0, background false. Once it returns, call finish with the integer printed by shell "
                    "as the snapshot. Do not call any other tool."
                ),
            )
        ]
        nonce = 100000 + secrets.randbelow(900000)
        traces = []
        for turn, (name, args) in enumerate(
            [
                ("shell", dict(command="echo ready", seconds=0, background=False)),
                ("finish", dict(snapshot=nonce)),
            ],
            1,
        ):
            reply, meta = generate_once(
                trial,
                turn,
                run / str(turn),
                model,
                history,
                key=key,
                limit=RULES["generation_limit"],
            )
            calls = reply["calls"]
            if (
                reply["status"] != "completed"
                or len(calls) != 1
                or not 0
                < reply["usage"]["input_tokens"]
                < threshold(RULES["models"][model]["context_window"])
                or not reply["usage"]["output_tokens"]
                or calls[0]["name"] != name
                or calls[0]["arguments"] != args
                or not calls[0]["id"]
            ):
                raise ValueError(f"Failed synthetic {name} check")
            traces.append(meta["answer_sha256"])
            if turn == 1:
                result = dict(exit=0, output=str(nonce))
                history.extend([reply, feedback(reply, result, clock_info(1, turn, None, 0))])
        receipt = dict(binding=binding, run=run.name, answers=traces)
        write(record, receipt)
        return receipt


def check_models(campaign, conf, names, accounts):
    failures = {}
    for m in names:
        try:
            probe(campaign, conf, m, api_key(accounts, m))
        except Interrupted as exc:
            failures[m] = {"reason": exc.issue["code"], "http": exc.issue.get("http")}
        except (OSError, RuntimeError, KeyError, ValueError) as exc:
            failures[m] = {"reason": type(exc).__name__}
    return failures


def require_probe(campaign, conf, model):
    path = campaign / "preflight" / model / "verified.json"
    if not path.is_file():
        raise ValueError(f"{model} needs a live tool preflight for this campaign")
    p = read(path)
    expected = dict(freeze=digest(conf), model=model)
    if (
        p.get("binding") != expected
        or not re.fullmatch("[0-9a-f]{16}", p.get("run", ""))
        or len(p.get("answers", [])) != 2
    ):
        raise ValueError("Preflight does not match the campaign")
    for step, expected_sha in enumerate(p["answers"], 1):
        folder = path.parent / p["run"] / str(step)
        intent = read(folder / "intent.json")
        answer = folder / "answer.json"
        if (
            intent["trial"] != "smoke-" + model
            or intent["model"] != model
            or intent["step"] != step
            or submission.sha(answer) != expected_sha
        ):
            raise ValueError("Changed preflight receipt")
        reply = read(answer)["reply"]
        if reply.get("status") != "completed" or not verified(model, reply):
            raise ValueError("Unverified preflight response")
    return digest(p)


def deployment(root, lock):
    """Operator attestations are distinct from limits observable inside a guest."""
    profile = read(root / "deployment.json")
    if not all(
        profile.get(k)
        for k in (
            "hardware",
            "placement",
            "capacity",
            "storage",
            "monitoring",
            "calibration",
            "network",
        )
    ):
        raise ValueError("Incomplete deployment evidence")
    if (
        profile["freeze"] != digest(lock)
        or profile["budget"] != resources.budget()
        or not all(re.fullmatch("sha256:[0-9a-f]{64}", profile["images"][t]) for t in lock["tasks"])
    ):
        raise ValueError("Wrong deployment or image evidence")
    return profile


def require_conditions(conditions):
    if (
        conditions["cpus"] != resources.VCPUS
        or conditions["memory_bytes"] != resources.MEMORY_GIB * 1024**3
    ):
        raise ValueError("Measured limits differ from the paper budget")
