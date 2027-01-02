"""Private JSONL side of an operator-provided model adapter. Cannot start a trial."""

import json
import sys
from contextlib import redirect_stdout
from importlib import import_module


def serve(driver, *options):
    module, factory = driver.split(":")
    wire = sys.stdout
    with redirect_stdout(sys.stderr):
        generate = getattr(import_module(module), factory)(*options)
        for line in sys.stdin:
            event = json.loads(line)
            if event["type"] == "end":
                return
            if event["type"] != "generate":
                raise ValueError("Unexpected controller event")
            reply = generate(event)
            reply.setdefault("turn", event["turn"])
            print(json.dumps(reply, allow_nan=False), file=wire, flush=True)


if __name__ == "__main__":
    serve(*sys.argv[1:])
