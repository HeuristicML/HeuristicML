"""Summarize billed calls and independently check submitted and replayed source hashes."""
import argparse
import json
from pathlib import Path
from collections import defaultdict

from .api import Ledger, price, totals, verified, dump, LIMIT
from .box import tree, sha, validate_name

def read(p):
    return json.loads(p.read_text())

def verify_replay(path, submission=None):
    r = read(path / "run.json")
    if r["status"] != "scored":
        raise ValueError(f"Unscored replay {path}: {r['status']}")
    if submission and r["source_sha256"] != submission["files_sha256"]:
        raise ValueError("Source differs from the submitted program")
    if r["manifest_sha256"] != sha(path / "manifest.json"):
        raise ValueError("Input manifest changed")
    if (path / "predictions").is_dir() and tree(path / "predictions") != read(path/"predictions.sha256.json"):
        raise ValueError("Predictions changed")
    m = read(path / "metrics.json")
    phases = ["encode", "decode", "score"] if r["task"] == "compression" else ["solve", "score"]
    if [q["phase"] for q in r["steps"]] != phases:
        raise ValueError("Missing or unexpected replay stage")
    if any(q["image"] != r["judge_image" if q["phase"] == "score" else "solver_image"]
           or q["exit"] or q["timeout"] or q["oom"] for q in r["steps"]):
        raise ValueError("Invalid success state")
    return dict(metric=m["metric"], score=m["score"], n=m["n"], task=r["task"],
                wall_s=round(sum(q["elapsed_s"] for q in r["steps"][:-1]), 3),
                cpu_s=round(sum(q["usage"].get("cpu_s",0) for q in r["steps"][:-1]), 3),
                judge_s=r["steps"][-1]["elapsed_s"])

def campaign(path, strict=False):
    path=Path(path)
    if not (path/"ledger.jsonl").is_file():
        raise ValueError("Missing campaign ledger")
    with Ledger(path).lock() as (records, _):
        calls=defaultdict(list)
        pending={}
        ids=set()
        for r in records:
            tid = r["txn"]
            if r["event"] == "reserve":
                if tid in pending and (not r.get("response_id") or pending[tid]["usd"] != r["usd"]):
                    raise ValueError("Duplicate reservation")
                pending[tid] = r
                continue
            old=pending.pop(tid)
            if old["attempt"] != r["attempt"] or old["usd"] < r["usd"]:
                raise ValueError("Inconsistent reservation")
            if r["event"] == "reject" and r["usd"]==0:
                continue
            if (r["event"] != "charge" or not verified(r) or price(r["usage"]) != r["usd"]
                    or r["id"] in ids):
                raise ValueError(f"Invalid receipt {tid}")
            ids.add(r["id"])
            calls[r["attempt"]].append(r)
    billed=totals(records)
    holds=read(path/"incidents.json") if (path/"incidents.json").is_file() else {}
    for txn,v in holds.items():
        if (txn not in pending or v["held_usd"]!=pending[txn]["usd"]
                or v["attempt"]!=pending[txn]["attempt"] or not v["reason"]):
            raise ValueError("Incident does not match a reserved request")
    if sum(billed.values()) > LIMIT or (strict and set(holds)!=set(pending)):
        raise ValueError(f"Unresolved spend {billed}")
    result={}
    for name in sorted({r["attempt"] for r in records}):
        rows=calls[name]
        d=path/name
        stats=dict(**totals(records,name), requests=len(rows),
                   incomplete=sum(row["status"]!="completed" for row in rows),
                   api_s=round(sum(row["elapsed_s"] for row in rows),2))
        for key in ("input_tokens","output_tokens"):
            stats[key]=sum(row["usage"][key] for row in rows)
        for key in ("cached_tokens","cache_write_tokens"):
            stats[key]=sum(row["usage"]["input_tokens_details"].get(key,0) for row in rows)
        stats["reasoning_tokens"]=sum(row["usage"]["output_tokens_details"].get("reasoning_tokens",0)
                                     for row in rows)
        if name=="preflight":
            result[name]=stats
            continue
        config=read(d/"config.json")
        stats.update(task=config["args"]["task"], lab_run=config["lab_run"],
                     start=config["start"], prompt_sha256=sha(d/"prompt.md"))
        if config["args"].get("svm_replacement"):
            source=validate_name(config["args"]["svm_replacement"])
            seed=config["environment"]["starter"]
            parent=read(path/source/"submission.json")
            if (seed["trial"] != source or seed["files_sha256"] != parent["files_sha256"]
                    or not config["args"].get("exclude_coordinate_gradient")
                    or seed["setup"]["exit"] or parent["utc"] > config["start"]):
                raise ValueError("Inconsistent controlled follow-up")
            stats["starter"]=source
        recovery=d/"recovery.jsonl"
        resets={json.loads(line)["after"] for line in recovery.read_text().splitlines()} if recovery.is_file() else set()
        current=None
        for row in rows:
            if row["previous"] != current and not (row["previous"] is None and current in resets):
                raise ValueError(f"Discontinuous response history for {name}")
            current=row["id"]
        stats["state"]="in_progress"
        if (d/"submission.json").exists():
            sub=read(d/"submission.json")
            if (not rows or current != sub["response"] or tree(d/"solution") != sub["files_sha256"]
                    or sub["budget"] != totals(records,name) or sub["turn"] != len(rows)):
                raise ValueError(f"Wrong submission for {name}")
            stats.update(state="frozen", finish=sub["utc"])
            if (d/"evaluation"/"metrics.json").is_file():
                stats.update(state="scored",replay=verify_replay(d/"evaluation",sub))
                if (read(d/"evaluation"/"run.json")["solver_image"] != config["environment"]["image"]
                        or stats["replay"]["task"] != config["args"]["task"]):
                    raise ValueError(f"Replay mismatch {name}")
        trace=d/"trace.jsonl"
        if trace.is_file():
            events=[json.loads(line) for line in trace.read_text().splitlines()]
            log=[]
            for event in events:
                if event["response"] != rows[event["turn"]-1]["id"]:
                    raise ValueError(f"Missing receipt {event['response']}")
                # Keep discovery data and any displayed corpus text in the private trace.
                res=event.get("result",{})
                log.append(dict(turn=event["turn"],utc=event["utc"],tool=event.get("tool"),
                                exit=res.get("exit"),timeout=res.get("timeout"),oom=res.get("oom"),
                                elapsed_s=res.get("elapsed_s",0),cpu_s=res.get("usage",{}).get("cpu_s",0)))
            stats.update(trace_sha256=sha(trace), development=log)
        elif (d/"development.json").is_file():
            stats.update(read(d/"development.json"))
        if strict and stats["state"] != "scored":
            raise ValueError(f"Missing final grade {name}")
        dev=stats.pop("development",[])
        stats["shell_calls"]=sum(item["tool"]=="shell" for item in dev)
        stats["shell_failures"]=sum(item["exit"] not in (None,0) for item in dev)
        stats["shell_wall_s"]=round(sum(item["elapsed_s"] for item in dev),3)
        stats["shell_cpu_s"]=round(sum(item["cpu_s"] for item in dev),3)
        if strict and trace.is_file():
            dump(d/"development.json",dict(development=dev,trace_sha256=stats["trace_sha256"]))
        result[name]=stats
    return dict(billed=billed, attempts=result)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("campaign",type=Path)
    p.add_argument("--strict",action="store_true",help="Require all grades and save redacted development receipts")
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    r=campaign(a.campaign,a.strict)
    if a.out:
        dump(a.out,r)
    for name,q in r["attempts"].items():
        score=q.get("replay",{})
        print(f"{name:20} {q['requests']:>3} calls  USD {q['charge']:7.4f}  {q.get('state','')} "
              f"{score.get('score','')} {score.get('metric','')}")
    print(r["billed"])

if __name__ == "__main__":
    main()
