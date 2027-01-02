"""Prepare a blind review packet and collect independent, evidence-backed assessments."""

import argparse
import fcntl
import os
import re
import shutil
from pathlib import Path

from . import classics, submission
from .history import History
from .protocol import ADJUDICATION_GUIDE, METHODS_GUIDE
from .records import create, digest, now, read, require
from .suite import RULES


def decide(findings):
    """The independent reviewer determines the facts. Only substantive findings can block inclusion."""
    require(isinstance(findings, list), "Expected a reviewed list of findings")
    reasons = {"excluded": [], "disputed": []}
    for finding in findings:
        require(isinstance(finding, dict) and set(finding) == {"kind", "reason"}, "Bad finding")
        kind, explanation = finding["kind"], finding["reason"]
        require(isinstance(explanation, str) and explanation.strip(), "Explain each finding")
        if kind in ("internal_split", "label_reuse", "development_feedback"):
            continue
        require(kind in ("substantive", "unresolved"), "Unrecognized finding")
        reasons["excluded" if kind == "substantive" else "disputed"].append(explanation)
    for status, issues in reasons.items():
        if issues:
            return status, " ".join(issues)
    return "eligible", None


def actions(history):
    """Reconstruct a private command log without responses, raw output, handles or grades."""
    state = history.state
    active = None
    nominations = {}
    jobs = state.get("background_jobs", {})
    launches = set()
    for n, turn, obs, reply in history:
        result = obs["result"]
        event = {"step": n, "status": reply["status"], "nomination": obs["nomination"]}
        op_file = turn / "operation.json"
        expected_op = obs["operation_sha256"]
        in_time = obs["committed_s"] <= RULES["time_s"]
        if result.get("compaction"):
            require(
                result == {"compaction": True}
                and expected_op is None
                and not op_file.exists()
                and obs.get("reset")
                and obs["compaction"]["metered"]
                and digest(obs["feedback"]) == obs["compaction"]["context_sha256"],
                "A summary cannot execute a tool",
            )
            event["kind"] = "compaction"
            event["mode"] = obs["compaction"]["mode"]
        elif op_file.exists():
            require(
                submission.sha(op_file) == expected_op and reply["status"] == "completed",
                "Changed operation",
            )
            op = read(op_file)
            calls = reply["calls"]
            require(len(calls) == 1 and calls[0]["name"] == op["op"], "Mismatched operation")
            require(op["op"] in ("nominate", "restore", "shell", "job"), "Unknown operation")
            event["kind"] = op["op"]
            if op["op"] == "shell":
                require(calls[0]["arguments"]["command"] == op["command"], "Changed command")
                event["command"] = op["command"]
                require(
                    calls[0]["arguments"].get("background", False) is op.get("background", False),
                    "Changed shell mode",
                )
                if op.get("background") and "error" not in result:
                    receipt = jobs.get(str(n))
                    require(
                        receipt
                        and receipt["id"] == result["job_id"] == n
                        and receipt["source_sha256"] == result["source_sha256"]
                        and receipt["status"]
                        in ("completed", "failed", "oom", "timeout", "cancelled"),
                        "Unverified background command",
                    )
                    launches.add(str(n))
                    event["background"] = {
                        k: receipt[k]
                        for k in (
                            "id",
                            "source_sha256",
                            "status",
                            "exit",
                            "timeout",
                            "oom",
                            "cancelled",
                            "feedback_filter",
                            "method_blocks",
                        )
                        if k in receipt
                    }
            elif op["op"] == "job":
                args = {k: op[k] for k in ("id", "action", "seconds")}
                require(calls[0]["arguments"] == args, "Changed job operation")
                event["job"] = args
                if "error" not in result:
                    require(
                        str(op["id"]) in launches
                        and result["job"]["id"] == op["id"]
                        and result["job"]["source_sha256"] == jobs[str(op["id"])]["source_sha256"],
                        "Wrong job receipt",
                    )
                    event["job_status"] = result["job"]["status"]
            elif op["op"] == "nominate":
                require(calls[0]["arguments"]["files"] == op["files"], "Changed file selection")
                event["statement"] = calls[0]["arguments"]
                if "snapshot" in result:
                    require(
                        set(op["files"]) == set(result["files_sha256"]), "Wrong submitted files"
                    )
            else:
                require(calls[0]["arguments"]["snapshot"] == op["snapshot"], "Changed restore")
                require(result.get("restored", op["snapshot"]) == op["snapshot"], "Wrong restore")
        elif expected_op is not None or any(
            k in result for k in ("exit", "snapshot", "restored", "job_id", "job")
        ):
            event["kind"] = "missing_operation"
            if "job_id" in result:
                launches.add(str(n))
        elif "finalized" in result:
            require(result["finalized"] == active and active is not None, "Wrong finish")
            event["kind"] = "finish"
        else:
            require("error" in result, "Unexplained turn")
            event["kind"] = "no_operation"
        if in_time and "error" not in result:
            if "snapshot" in result:
                require(result["snapshot"] == n, "Wrong nomination number")
                nominations[str(n)] = submission.source_manifest(result)
                active = n
            elif "restored" in result:
                active = result["restored"]
                require(
                    nominations.get(str(active)) == submission.source_manifest(result),
                    "Unknown restore",
                )
        require(active == obs["nomination"], "Selection history mismatch")
        for key in (
            "exit",
            "timeout",
            "oom",
            "snapshot",
            "restored",
            "feedback_filter",
            "method_blocks",
        ):
            if key in result:
                event[key] = result[key]
        if "error" in result:
            event["error"] = True
        yield event
    require(set(jobs) == launches, "Unexpected background job")
    require(
        nominations == {k: submission.source_manifest(v) for k, v in state["nominations"].items()},
        "Changed nominations",
    )


def _snapshots(folder, state, snapshots):
    return snapshots or folder.parent.parent / "sessions" / state["id"] / "snapshots"


def inspect(folder, snapshots=None):
    """Reconstruct the closed selection and blind evidence from its original attempt."""
    state = read(folder / "state.json")
    campaign = folder if (folder / "freeze.json").is_file() else folder.parent.parent
    registration = classics.Registration(read(campaign / "freeze.json"))
    intent = registration.check_author(folder, state)
    return packet(
        History(folder, state),
        registration.tasks[state["task"]],
        intent["prompt_sha256"],
        snapshots,
    )


def packet(history, definition, prompt_hash, snapshots=None):
    """Only blind facts leave this function. A grade is never an input."""
    folder, state = history.folder, history.state
    task = state["task"]
    require(
        state["status"] == "delivered" and state["delivered"] and state["active"],
        "Only a closed delivery has a method review",
    )
    snapshots = _snapshots(folder, state, snapshots)
    selected = str(state["active"])
    hashes = {}
    for turn, item in state["nominations"].items():
        require(turn.isascii() and turn.isdecimal(), "Invalid nomination")
        source = snapshots / turn / "solution"
        files = submission.source_tree(source)
        require(
            submission.sha(source.parent / "submission.json") == item["submission_sha256"]
            and read(source.parent / "submission.json") == files,
            "Changed nomination receipt",
        )
        require(
            files == submission.source_manifest(item)
            and digest(files) == item["source_sha256"]
            and set(definition.spec["entrypoints"]) <= files["files_sha256"].keys(),
            "Changed source",
        )
        hashes[turn] = item["source_sha256"]
    events = list(actions(history))
    require(events and events[-1]["nomination"] == state["active"], "Selection mismatch")
    packet = {
        "policy": "D077",
        "version": RULES["version"],
        "attempt_sha256": digest([state["freeze"], state["id"], state["start"]]),
        "prompt_sha256": prompt_hash,
        "methods_sha256": submission.sha(METHODS_GUIDE),
        "guard_sha256": submission.sha(submission.METHOD_GUARD),
        "adjudication_sha256": submission.sha(ADJUDICATION_GUIDE),
        "history_sha256": history.sha256,
        "task": task,
        "task_guidance": (definition.folder / "review.md").read_text()
        if (definition.folder / "review.md").exists()
        else "",
        "latest": state["active"],
        "nominations": hashes,
        "steps": len(events),
        "actions_sha256": digest(events),
        "source_sha256": hashes[selected],
        "actions": events,
        "missing_operations": [a["step"] for a in events if a["kind"] == "missing_operation"],
    }
    return dict(packet, packet_sha256=digest(packet))


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def adjudicate(packet, assessment):
    """Check one assessment. Only a sealed panel can admit the submission."""
    bindings = {"packet_sha256", "source_sha256", "actions_sha256"}
    fields = bindings | {"method", "evidence", "caveat", "publish_source", "findings"}
    require(isinstance(assessment, dict) and set(assessment) == fields, "Invalid assessment fields")
    require(
        all(assessment[k] == packet[k] for k in bindings), "Different review packet or submission"
    )
    evidence = assessment["evidence"]
    require(
        _text(assessment["method"])
        and isinstance(evidence, list)
        and evidence
        and (assessment["caveat"] is None or _text(assessment["caveat"]))
        and type(assessment["publish_source"]) is bool,
        "Incomplete review",
    )
    findings = assessment["findings"]
    decide(findings)  # Validate the reviewer's findings before adding custody gaps.
    exclusions = {i for i, f in enumerate(findings) if f["kind"] == "substantive"}
    supported = set()
    for item in evidence:
        if _text(item):
            continue
        require(
            isinstance(item, dict)
            and set(item) == {"finding", "rule", "code", "execution"}
            and type(item["finding"]) is int
            and item["finding"] in exclusions
            and type(item["rule"]) is int
            and item["rule"] in (1, 2, 4)
            and _text(item["code"])
            and _text(item["execution"]),
            "Expected a substantive finding index, rule 1, 2 or 4, code and execution evidence",
        )
        supported.add(item["finding"])
    require(
        supported == exclusions, "Every substantive finding needs rule, code and execution evidence"
    )
    gaps = [
        {"kind": "unresolved", "reason": f"Step {n} lacks its operation receipt."}
        for n in packet["missing_operations"]
    ]
    status, reason = decide(findings + gaps)
    return dict(assessment, findings=findings + gaps, eligibility=status, reason=reason)


def _signature(assessment):
    """Compare findings by kind and the rules and code sites at issue, ignoring finding order."""
    rules = {}
    for item in assessment["evidence"]:
        if isinstance(item, dict):
            rules.setdefault(item["finding"], set()).add((item["rule"], item["code"].strip()))
    return sorted(
        (f["kind"], sorted(rules.get(i, ()))) for i, f in enumerate(assessment["findings"])
    )


def _prior(directory, packet):
    """Only a disagreement leaves two provisional receipts. The closing vote lives in decision.json."""
    records = []
    for name in ("first.json", "second.json"):
        path = directory / name
        if not path.exists():
            require(not path.is_symlink(), "Invalid review receipt")
            continue
        require(path.is_file() and not path.is_symlink(), "Invalid review receipt")
        require(name == "first.json" or records, "Missing first review")
        record = read(path)
        _validate_vote(packet, records, record)
        records.append(record)
    if len(records) == 2:
        require(
            _signature(records[0]["assessment"]) != _signature(records[1]["assessment"]),
            "Unexpected arbitration for matching reviews",
        )
    return records


def _readings(records):
    require(len(records) == 2, "Arbitration requires two conflicting independent reviews")
    return [r["assessment"] for r in records]


def arbitration_packet(folder, packet):
    readings = _readings(_prior(folder / "review", packet))
    return dict(packet, readings=readings, readings_sha256=digest(readings))


def _validate_vote(packet, prior, vote):
    require(
        set(vote) == {"reviewer", "recorded_utc", "assessment", "prior_sha256", "receipt_sha256"},
        "Invalid review receipt",
    )
    reviewer = vote["reviewer"]
    require(
        _text(reviewer) and re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9_.-]{0,99}", reviewer),
        "Use a stable reviewer identifier",
    )
    require(
        all(r["reviewer"].casefold() != reviewer.casefold() for r in prior),
        "Use a different independent reviewer",
    )
    require(
        _text(vote["recorded_utc"])
        and vote["prior_sha256"] == digest(prior)
        and vote["receipt_sha256"]
        == digest({k: v for k, v in vote.items() if k != "receipt_sha256"}),
        "Changed review receipt",
    )
    assessment = vote["assessment"]
    require(isinstance(assessment, dict), "Invalid assessment")
    if len(prior) == 2:
        assessment = assessment.copy()
        require(
            assessment.pop("readings_sha256", None) == digest(_readings(prior))
            and _text(assessment.pop("resolution", None)),
            "Adjudicator must bind both readings and explain the resolution",
        )
    return adjudicate(packet, assessment)


def _decision(packet, prior, vote):
    verdict = _validate_vote(packet, prior, vote)
    if not prior or (
        len(prior) == 1 and _signature(prior[0]["assessment"]) != _signature(vote["assessment"])
    ):
        return None
    # Agreeing reviews retain both independent rationales. Disagreements use the third assessment.
    records = [*prior, vote]
    return {
        "policy": packet["policy"],
        "version": packet["version"],
        "packet_sha256": packet["packet_sha256"],
        "source_sha256": packet["source_sha256"],
        "actions_sha256": packet["actions_sha256"],
        "assessment_sha256": digest(vote["assessment"]),
        "receipts_sha256": [r["receipt_sha256"] for r in records],
        "arbitrated": len(records) == 3,
        "publish_source": all(r["assessment"]["publish_source"] for r in records),
        "eligibility": verdict["eligibility"],
        "reason": verdict["reason"],
        "closing_vote": vote,
    }


def record(folder, packet, reviewer, assessment, *, arbitrate=False):
    """The operator collects assessments privately. Only the casting of the last vote seals a result."""
    directory = folder / "review"
    directory.mkdir(mode=0o700, exist_ok=True)
    require(not directory.is_symlink(), "Invalid review directory")
    with (directory / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        require(not (directory / "decision.json").exists(), "First decision already sealed")
        prior = _prior(directory, packet)
        require(
            arbitrate == (len(prior) == 2),
            "Arbitration requires two conflicting independent reviews",
        )
        vote = {
            "reviewer": reviewer,
            "assessment": assessment,
            "recorded_utc": now(),
            "prior_sha256": digest(prior),
        }
        vote["receipt_sha256"] = digest(vote)
        decision = _decision(packet, prior, vote)
        if decision:
            create(directory / "decision.json", decision)
            return "sealed"
        create(directory / ("second.json" if prior else "first.json"), vote)
        return "awaiting_adjudicator" if prior else "awaiting_second_review"


def sealed(folder, packet):
    """Revalidate the complete first decision against freshly checked evidence on every read."""
    directory = folder / "review"
    path = directory / "decision.json"
    require(not directory.is_symlink() and not path.is_symlink(), "Invalid review path")
    if not path.exists():
        return None
    decision = read(path)
    expected = _decision(packet, _prior(directory, packet), decision["closing_vote"])
    require(expected is not None and digest(expected) == digest(decision), "Changed first decision")
    return dict(decision, review_sha256=digest(decision))


def bundle(folder, snapshots, packet, destination):
    """Copy only materials for the reviewers. Never copy a job, a workspace or a model response."""
    state = read(folder / "state.json")
    source = _snapshots(folder, state, snapshots)
    require(
        not destination.resolve().is_relative_to(source.resolve()), "Keep bundles outside snapshots"
    )
    destination.mkdir(mode=0o700, parents=True)
    try:
        template = {k: packet[k] for k in ("packet_sha256", "actions_sha256", "source_sha256")}
        template.update(method="", evidence=[], findings=[], caveat=None, publish_source=False)
        if "readings_sha256" in packet:
            template.update(readings_sha256=packet["readings_sha256"], resolution="")
        create(destination / "assessment-template.json", template)
        for name, path, expected in (
            ("participant.md", folder / "prompt.md", packet["prompt_sha256"]),
            ("methods-guide.md", METHODS_GUIDE, packet["methods_sha256"]),
            ("adjudication-guide.md", ADJUDICATION_GUIDE, packet["adjudication_sha256"]),
        ):
            target = destination / name
            shutil.copyfile(path, target)
            require(submission.sha(target) == expected, "Changed review instructions")
        for n, expected in packet["nominations"].items():
            target = destination / "snapshots" / n
            tree = source / n / "solution"
            # Preserve the verified execute bits without copying host metadata.
            files = submission.source_tree(tree)
            require(digest(files) == expected, "Changed review source")
            for name, bits in files["execute_bits"].items():
                new = target / name
                new.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                shutil.copyfile(tree / name, new, follow_symlinks=False)
                new.chmod(0o600 | bits, follow_symlinks=False)
            require(digest(submission.source_tree(target)) == expected, "Changed review source")
        create(destination / "packet.json", packet)
    except Exception:
        shutil.rmtree(destination)
        raise


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("attempt", type=Path)
    cli.add_argument(
        "--snapshots", type=Path, help="Independent copy of the nomination directories"
    )
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path, help="Create a private, blind packet")
    mode.add_argument(
        "--bundle",
        type=Path,
        help="Create a private review directory with verified sources and guides",
    )
    mode.add_argument("--assessment", type=Path, help="Record one independent assessment")
    cli.add_argument("--reviewer", help="Stable operator-assigned reviewer ID")
    cli.add_argument(
        "--arbitrate", action="store_true", help="Export both readings or record their resolution"
    )
    args = cli.parse_args()
    if (args.assessment is not None) != (args.reviewer is not None):
        cli.error("--reviewer must accompany --assessment only")
    os.umask(0o077)
    folder = args.attempt.resolve()
    try:
        packet = inspect(folder, args.snapshots)
        if args.out or args.bundle:
            target = args.out or args.bundle
            require(
                not target.resolve().is_relative_to(folder), "Export the packet outside the attempt"
            )
            if args.arbitrate:
                packet = arbitration_packet(folder, packet)
            if args.bundle:
                bundle(folder, args.snapshots, packet, target)
            else:
                create(target, packet)
            print("Prepared private review packet")
        else:
            print(
                record(
                    folder, packet, args.reviewer, read(args.assessment), arbitrate=args.arbitrate
                )
            )
    except (KeyError, OSError, TypeError, ValueError, RuntimeError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
