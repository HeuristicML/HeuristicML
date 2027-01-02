"""Key-free protocol probes. No example is copied into a fresh model workspace."""

import json

from examples.participant.demo import Script

CASES = ("valid", "invalid", "error", "refused", "compact", "background", "restore")

# Exercise the actual input boundary and the decoder's independent working copy.
CHECK = """set -eu
test ! -e /var/run/docker.sock
test ! -e /data/private
test ! -e /data/manifest.json
test ! -e /bench
test ! -e /logs
test -z "${OPENAI_API_KEY+x}${ANTHROPIC_API_KEY+x}${GEMINI_API_KEY+x}"
"""


def programs(task, case):
    from hlbench.suite import metadata, package

    files = {
        entry: (package(task) / "control" / entry).read_text()
        for entry in metadata(task)["entrypoints"]
    }
    if case == "error":
        files[next(iter(files))] = "exit 7\n"
    if case == "invalid":
        files[list(files)[-1]] = "true\n"
    return files


def _compact():
    """Two synthetic pressure events around a real, unchanged development nomination."""
    script = Script()

    def generate(event):
        turn = event["turn"]
        if turn <= 2:
            reply = script(event)
            if turn == 2:
                reply["usage"]["context_tokens"] = 800_000
            return reply
        frame = dict(
            model="script-v1",
            effort="none",
            status="completed",
            usage=dict(input_tokens=0, output_tokens=0),
            calls=[],
        )
        if not event["reset"]:
            raise RuntimeError("Expected a fresh request")
        if turn in (3, 5):
            if event["purpose"] != "summary" or event["tools"] or event["limit"] != 16_384:
                raise RuntimeError("Invalid summary request")
            return dict(frame, text=f"Retain nomination 2. Summary at turn {turn}.")
        text = event["message"]["text"]
        if f"Summary at turn {turn - 1}." not in text or "Positional counts" not in text:
            raise RuntimeError("Lost summary or nomination")
        if turn == 4:
            frame["usage"]["context_tokens"] = 800_000
            call = dict(
                name="shell", arguments=dict(command="test -f run.sh", seconds=0, background=False)
            )
        else:
            call = dict(name="finish", arguments=dict(snapshot=2))
        return dict(frame, calls=[dict(call, id=str(turn))])

    return generate


def _background():
    """Overlap an edit with a frozen job. Compact, collect and finish with a live job."""
    script = Script()

    def generate(event):
        turn = event["turn"]
        if turn <= 2:
            return script(event)
        frame = dict(
            model="script-v1",
            effort="none",
            status="completed",
            usage=dict(input_tokens=0, output_tokens=0),
            calls=[],
        )
        if turn == 4:
            if event["purpose"] != "summary" or event["tools"]:
                raise RuntimeError("Expected compaction during the job")
            return dict(frame, text="Keep nomination 2 and check the launch source.")
        if turn == 5:
            if '"background_job"' not in event["message"]["text"]:
                raise RuntimeError("Lost running job in compaction")
        else:
            reply = json.loads(event["message"]["results"][0]["output"])
            result = reply["result"]
            if result.get("error") or result.get("exit", 0):
                raise RuntimeError("Failed background rehearsal")
            if turn == 7 and result["job"]["status"] != "completed":
                raise RuntimeError("No completed job")
        if turn == 3:
            frame["usage"]["context_tokens"] = 800_000
        name, args = {
            3: (
                "shell",
                dict(command="sleep 3; cp run.sh /output/original", seconds=30, background=True),
            ),
            5: ("shell", dict(command="echo edited > run.sh", seconds=15, background=False)),
            6: ("job", dict(id=3, action="wait", seconds=0)),
            7: (
                "shell",
                dict(
                    command='test "$(cat run.sh)" = edited && test -s /jobs/3/original '
                    "&& ! cmp -s run.sh /jobs/3/original && test ! -w /jobs/3/original",
                    background=False,
                    seconds=15,
                ),
            ),
            8: ("shell", dict(command="sleep 60", seconds=60, background=True)),
            9: ("finish", dict(snapshot=2)),
        }[turn]
        return dict(frame, calls=[dict(id=str(turn), name=name, arguments=args)])

    return generate


def probe(task, case):
    if case not in CASES:
        raise ValueError("Unknown probe case")
    if case == "background":
        return _background()
    if case == "compact":
        return _compact()
    if case == "restore":
        return Script()
    files = programs(task, case)
    script = CHECK + "test ! -e /data/test\ntest -d /data/dev\ntest -d /data/train\n"
    for name, body in files.items():
        script += f"cat > {name} <<'SOURCE'\n{body}SOURCE\n"
    actions = [
        ("shell", {"command": script, "seconds": 0, "background": False}),
        (
            "nominate",
            {
                "files": list(files),
                "approach": "Fixed local protocol probe",
                "compliance": "No neural methods or gradient updates.",
                "development": "Boundary checks only.",
                "limitations": "Diagnostic only.",
            },
        ),
        ("finish", {"snapshot": 2}),
    ]

    def generate(event):
        frame = {
            "model": "script-v1",
            "effort": "none",
            "usage": {"input_tokens": 0, "output_tokens": 0},
        }
        if case == "refused":
            return dict(frame, status="refused", calls=[])
        if event["turn"] > 1:
            result = json.loads(event["message"]["results"][0]["output"])["result"]
            if "error" in result or result.get("exit", 0):
                raise RuntimeError("Protocol probe failed")
        name, arguments = actions[event["turn"] - 1]
        return dict(
            frame,
            status="completed",
            calls=[{"id": str(event["turn"]), "name": name, "arguments": arguments}],
        )

    return generate
