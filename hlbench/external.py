"""Model-independent JSON-lines interface. Run on the trusted host, never in agent space."""
import argparse
import base64
import json
from pathlib import Path
import sys

from .agent import TOOLS, instructions, bridge, log_event
from .api import now, dump
from .box import TASKS, IMAGE, tree, validate_name


def transact(a):
    path=Path(a.out)
    path.mkdir(parents=True)
    settings=bridge(a,"start")
    if "error" in settings:
        raise ValueError(settings["error"])
    rules, packages, task = instructions(a)
    parts = [rules, packages]
    if a.turns is not None:
        parts.append(f"You have up to {a.turns} tool calls including submit. "
                     "Use several meaningful dev iterations if feasible. The last call must be submit.")
    text="\n\n".join([*parts,task])
    (path/"prompt.md").write_text(text)
    dump(path/"config.json",dict(environment=settings,start=now(),tools=TOOLS,agent=a.identity,
                                 call_limit=a.turns, exclude_coordinate_gradient=a.exclude_coordinate_gradient))
    print(json.dumps(dict(prompt=text,tools=TOOLS)),flush=True)
    for turn,line in enumerate(sys.stdin,1):
        item=json.loads(line)
        name=item["name"]
        args=item["arguments"]
        if name=="shell":
            # Permit only model-facing fields. The participant never selects mounts or host paths.
            r=bridge(a,"shell",command=str(args["command"]),seconds=int(args["seconds"]))
        elif name=="submit":
            r=bridge(a,"submit",files=args["files"])
            if "source" in r:
                solution=path/"solution"
                for rel,data in r["source"].items():
                    p=solution.joinpath(*(validate_name(x) for x in rel.split("/")))
                    p.parent.mkdir(parents=True,exist_ok=True)
                    p.write_bytes(base64.b64decode(data,validate=True))
                dump(path/"submission.json",dict(utc=now(),turn=turn,agent=a.identity,
                     statement=args,files_sha256=tree(solution)))
                print(json.dumps({"frozen":True}),flush=True)
                return
        else:
            r={"error":"Expected shell or submit"}
        log_event(path/"trace.jsonl",dict(turn=turn,tool=name,args=args,result=r))
        print(json.dumps(r),flush=True)
        if turn == a.turns:
            raise RuntimeError("Tool call budget exhausted without submission")
    raise RuntimeError("Agent disconnected without a submission")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("task",choices=TASKS)
    for name in ("identity","name","root","data","out"):
        p.add_argument("--"+name,required=True)
    p.add_argument("--image",default=IMAGE)
    p.add_argument("--ssh")
    p.add_argument("--repo",default=".")
    p.add_argument("--turns",type=int,help="Maximum tool calls including submit")
    p.add_argument("--exclude-coordinate-gradient", action="store_true",
                   help="Apply the stricter detection-02 instruction")
    a=p.parse_args()
    if a.turns is not None and a.turns < 1:
        p.error("Use a positive tool call limit")
    validate_name(a.name)
    transact(a)

if __name__=="__main__":
    main()
