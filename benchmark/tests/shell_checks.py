"""Key-free external driver for the Linux tool and method contract on translation."""

import json

COMMAND = """set -eu
test ! -e /data/test
test ! -e /data/private
test ! -e /records
test ! -e /logs
test -s /methods-guide.md
test ! -e /tests
test ! -e /background
test ! -e /delivery
test ! -e /opt/benchmark
test -z "${OPENAI_API_KEY+x}"
printf 'int main(){return 0;}' > sample.cpp
g++ sample.cpp && ./a.out
python - <<'CHECK'
from multiprocessing import Pool
from sklearn.linear_model import LogisticRegression
with Pool(2) as pool:
    if pool.map(abs, [-1, -2]) != [1, 2]:
        raise RuntimeError("Multiprocessing unavailable")
X=[[0],[1],[2],[3]]
y=[0,0,1,1]
try:
    LogisticRegression().fit(X,y)
except RuntimeError as e:
    assert "Rule 2" in str(e)
else:
    raise AssertionError("Missing guard")
LogisticRegression(solver='newton-cg').fit(X,y)
CHECK
echo 'cp /data/test/source.de /output/predictions.en' >run.sh
python -c 'print("bounded "*6000)'
"""


def driver():
    def generate(event):
        step = event["turn"]
        if step > 1:
            result = json.loads(event["message"]["results"][0]["output"])["result"]
            assert not result.get("error"), result
            if step == 2:
                assert result["exit"] == 0 and result["method_blocks"]
                assert len(result["output"].encode()) <= 24012
            if step == 3:
                assert result["timeout"] is True
            if step == 4:
                assert result["exit"] == 0
        name, arguments = [
            ("shell", dict(command=COMMAND, seconds=60, background=False)),
            ("shell", dict(command="(sleep 3; touch late) & wait", seconds=1, background=False)),
            ("shell", dict(command="sleep 3; test ! -e late", seconds=10, background=False)),
            (
                "nominate",
                dict(
                    files=["run.sh"],
                    approach="Copy control",
                    development="Tool checks",
                    compliance="Only the joint Newton operation ran.",
                    limitations="Diagnostic.",
                ),
            ),
            ("finish", dict(snapshot=4)),
        ][step - 1]
        return dict(
            model="tool-check",
            effort="none",
            status="completed",
            usage=dict(input_tokens=0, output_tokens=0),
            calls=[dict(id=str(step), name=name, arguments=arguments)],
        )

    return generate
