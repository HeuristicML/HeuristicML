"""Validate a frozen worker and probe model tool continuation without running model code."""

import argparse
import fcntl
import json
from pathlib import Path
import secrets
import shlex
import shutil
import subprocess

from . import box, doctor
from .funding import Book, CreditLimit, account
from .protocol import TOOLS, RULES, digest, feedback, clock_info
from .providers import account_label, validate_roster
from .transport import funded_once, read, write, Interrupted


def worker(image, lean):
    system, cpus, mem = doctor.docker("info", "--format", "{{.OSType}} {{.NCPU}} {{.MemTotal}}").split()
    engine = dict(os=system, cpus=int(cpus), bytes=int(mem))
    guest, codec = doctor.inspect(image), doctor.inspect(lean)
    report = doctor.diagnose(engine, guest, shutil.disk_usage(Path.cwd()).free, codec, "compression")
    if not report["ready"]:
        raise RuntimeError(" ".join(report["problems"]))
    for script, seconds, timeout in [("echo ok", 10, False), ("sleep 10", 2, True)]:
        r = box.execute(image, ["bash", "-c", script], {}, seconds)
        if (
            r["timeout"] != timeout
            or r["exit"] != (137 if timeout else 0)
            or r["usage"].get("cpu_s", 0) <= 0
        ):
            raise RuntimeError("Container execution or CPU accounting failed")
    return report


def check_worker(conf, host=None, repo=".", *, source_only=False):
    from .classics import identity

    validate_roster(RULES["models"])
    if conf["files"] != identity() or conf["tools"] != TOOLS or conf["rules"] != RULES:
        raise ValueError("Source differs from campaign freeze")
    if set(conf["tasks"]) != set(RULES["tasks"]):
        raise ValueError("The freeze must cover the registered tasks")
    ids = {task: spec["data"]["image_id"] for task, spec in conf["tasks"].items()}
    lean = ids.pop("compression")
    if len(set(ids.values())) != 1:
        raise ValueError("Expected one shared scientific image")
    image = next(iter(ids.values()))
    if not host:
        return dict(ready=True) if source_only else worker(image, lean)
    command = (
        "cd "
        + shlex.quote(repo)
        + " && "
        + shlex.join(["python3", "-B", "-m", "hlbench.preflight", image, lean])
    )
    if source_only:
        command += " --source-only"
    result = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=12", "--", host, command],
        timeout=150,
        text=True,
        capture_output=True,
        check=True,
    )
    report = json.loads(result.stdout)
    if report["files"] != conf["files"] or not report["ready"]:
        raise ValueError("Worker differs from campaign freeze")
    return report


def probe(campaign, conf, model, acct):
    """One paid two-turn check per frozen model/account. Neither tool invokes a shell."""
    folder = campaign / "preflight" / model
    folder.mkdir(parents=True, mode=0o700, exist_ok=True)
    trial = "smoke-" + model
    binding = dict(freeze=digest(conf), model=model, account=acct.name, pool=acct.pool)
    with (folder / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        record = folder / "verified.json"
        if record.exists() and read(record)["binding"] == binding:
            require_probe(campaign, conf, model, acct)
            return read(record)
        run = folder / secrets.token_hex(8)
        history = [
            dict(
                role="user",
                text=(
                    "Synthetic interface check. Call shell exactly once with command 'echo ready' "
                    "and seconds 0. Once it returns, call finish with the integer printed by shell "
                    "as the snapshot. Do not call any other tool."
                ),
            )
        ]
        nonce = 100000 + secrets.randbelow(900000)
        book = Book(campaign)
        traces = []
        for turn, (name, args) in enumerate(
            [("shell", dict(command="echo ready", seconds=0)), ("finish", dict(snapshot=nonce))], 1
        ):
            reply, meta = funded_once(
                book,
                acct,
                trial,
                turn,
                run / str(turn),
                model,
                history,
                limit=RULES["generation_limit"],
            )
            calls = reply["calls"]
            if (
                reply["status"] != "completed"
                or len(calls) != 1
                or not 0 < reply["usage"]["input_tokens"] < RULES["rollover_tokens"]
                or not reply["usage"]["output_tokens"]
                or calls[0]["name"] != name
                or calls[0]["arguments"] != args
                or not calls[0]["id"]
            ):
                raise ValueError(f"Failed synthetic {name} check")
            traces.append(meta["txn"])
            if turn == 1:
                result = dict(exit=0, output=str(nonce))
                history.extend([reply, feedback(reply, result, clock_info(1, turn, None, 0))])
        receipt = dict(binding=binding, transactions=traces)
        write(record, receipt)
        return receipt


def check_models(campaign, conf, names, accounts):
    failures = {}
    for m in names:
        try:
            probe(campaign, conf, m, account(accounts, account_label(m), campaign))
        except Interrupted as exc:
            failures[m] = {"reason": exc.issue["code"], "http": exc.issue.get("http")}
        except (CreditLimit, OSError, RuntimeError, KeyError, ValueError) as exc:
            failures[m] = {"reason": type(exc).__name__}
    return failures


def require_probe(campaign, conf, model, acct):
    path = campaign / "preflight" / model / "verified.json"
    if not path.is_file():
        raise ValueError(f"{model} needs a live tool preflight for this campaign")
    p = read(path)
    expected = dict(freeze=digest(conf), model=model, account=acct.name, pool=acct.pool)
    rows = {row["txn"]: row for row in Book(campaign).rows("smoke-" + model)}
    ids = p["transactions"]
    if (
        p["binding"] != expected
        or len(set(ids)) != 2
        or len(ids) != 2
        or any(
            i not in rows
            or rows[i]["outcome"] != "completed"
            or rows[i]["step"] != n
            or not json.loads(rows[i]["details"])["verified"]
            for n, i in enumerate(ids, 1)
        )
    ):
        raise ValueError("Preflight does not match the campaign or ledger")


if __name__ == "__main__":
    from .classics import identity

    parser = argparse.ArgumentParser(description="Offline checks on the evaluation host")
    parser.add_argument("image")
    parser.add_argument("lean")
    parser.add_argument("--source-only", action="store_true")
    args = parser.parse_args()
    report = dict(ready=True) if args.source_only else worker(args.image, args.lean)
    print(json.dumps(dict(files=identity(), **report)))
