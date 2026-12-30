"""Trusted operator helper. Keep provider authorization and billing outside the guest."""

import json
import subprocess
import sys


def run(arguments, generate, *, log=None):
    """Pass only message and tools to a model. The callback manages provider context."""
    command = [sys.executable, "-m", "hlbench.participant", *arguments]
    with subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=log,
        text=True,
        encoding="utf-8",
    ) as proc:
        for line in proc.stdout:
            event = json.loads(line)
            if event["type"] == "end":
                proc.stdin.close()
                if proc.wait():
                    raise RuntimeError(
                        f"Attempt interrupted ({event['reason']}). Inspect operator receipts."
                    )
                return event
            if event["type"] != "generate":
                raise RuntimeError("Unexpected bridge event")
            answer = generate(event)
            frame = {"turn": event["turn"], **answer}
            try:
                proc.stdin.write(json.dumps(frame, allow_nan=False) + "\n")
                proc.stdin.flush()
            except BrokenPipeError:
                # A response can arrive after the controller's deadline.
                # Keep its provider receipt. Read the terminal event without retrying.
                continue
    raise RuntimeError(f"No terminal event (controller exit {proc.returncode})")
