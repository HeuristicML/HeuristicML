"""Key-free protocol probes. No example is copied into a fresh model workspace."""

import json

from examples.participant.demo import Script

# Exercise the actual input boundary and the decoder's independent working copy.
CHECK = """set -eu
test ! -e /var/run/docker.sock
test ! -e /data/private
test ! -e /data/manifest.json
test ! -e /bench
test ! -e /logs
test -z "${OPENAI_API_KEY+x}${ANTHROPIC_API_KEY+x}${GEMINI_API_KEY+x}"
"""
CODEC = {
    "encode.sh": CHECK
    + """test ! -e /data/train
test ! -e /data/dev
touch encoder-state
gzip -n -1 -c "$1" > "$2"
""",
    "decode.sh": CHECK
    + """test ! -e /data
test ! -e encoder-state
test ! -e /output/archive
gzip -dc "$1" > "$2"
""",
}
PROGRAMS = {
    "translation": "cp /data/test/source.de /output/predictions.en",
    "vision": """python - <<'PYTHON'
import numpy as np
np.save('/output/scores.npy', np.zeros((1000,5000), dtype='f4'))
PYTHON""",
    "rain": """python - <<'PYTHON'
from pathlib import Path
import numpy as np
for p in Path('/data/test/input').glob('*.npy'):
    x = np.load(p, allow_pickle=False)
    np.save(Path('/output')/p.name, np.repeat(x[-1:], 12, axis=0))
PYTHON""",
    "speech": """python - <<'PYTHON'
from pathlib import Path
import numpy as np, soundfile as sf
for p in Path('/data/test/input').glob('*.wav'):
    x, _ = sf.read(p)
    np.stack([x,x]).astype('<f4').tofile(Path('/output')/(p.stem+'.f32'))
PYTHON""",
    "detection": """for c in aeroplane bicycle bird boat bottle bus car cat chair cow diningtable dog horse motorbike person pottedplant sheep sofa train tvmonitor; do
    touch "/output/comp3_det_test_${c}.txt"
done""",
}


def programs(task, case):
    if task == "compression":
        files = CODEC.copy()
        if case == "invalid":
            files["decode.sh"] += 'truncate -s 1 "$2"\n'
        elif case == "error":
            files["encode.sh"] += "exit 7\n"
        return files
    body = {"invalid": "true", "error": "exit 7"}.get(case, PROGRAMS[task])
    return {"run.sh": CHECK + body + "\n"}


def probe(task, case):
    if case == "valid" and task == "translation":
        return Script()
    files = programs(task, case)
    script = CHECK + "test ! -e /data/test\ntest -d /data/dev\ntest -d /data/train\n"
    for name, body in files.items():
        script += f"cat > {name} <<'SOURCE'\n{body}SOURCE\n"
    actions = [
        ("shell", {"command": script, "seconds": 0}),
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
            "usd": 0,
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
