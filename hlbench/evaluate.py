"""Independent offline replay of a frozen solution with a separate trusted judge."""
import argparse
import json
import math
import os
from pathlib import Path
import shutil
import tempfile

from .api import now, dump
from .box import TASKS, IMAGE, TIMEOUT, execute, image_id, tree, sha, inputs, entrypoints

REPO = Path(__file__).resolve().parents[1]

def replay(task, data, solution, out, image=IMAGE, seconds=TIMEOUT, judge_image=None):
    data, solution, out = map(Path, (data, solution, out))
    adapter = REPO / "tasks" / task
    files = tree(solution)
    receipt = solution.parent / "submission.json"
    if receipt.is_file() and json.loads(receipt.read_text())["files_sha256"] != files:
        raise ValueError("Source differs from frozen submission")
    if not entrypoints(task).issubset(files):
        raise ValueError("Entry point missing")
    if not all((data/d).is_dir() for d in ("train","dev","test","private")):
        raise ValueError("Incomplete dataset")
    manifest = data/"manifest.json"
    docker_image = image_id(image)
    judge = image_id(judge_image or image)
    run = dict(task=task, start=now(), solver_image=docker_image, judge_image=judge,
               source_sha256=files, manifest_sha256=sha(manifest),
               evaluator_sha256={f.name:sha(f) for f in sorted(adapter.glob("*.py"))},
               framework_sha256={f.name:sha(f) for f in sorted((REPO/"hlbench").glob("*.py"))},
               steps=[], status="started")
    out.mkdir(parents=True)
    shutil.copyfile(manifest, out/"manifest.json")
    pred = out / "predictions"
    pred.mkdir()

    def record(status):
        run.update(status=status, updated=now())
        dump(out/"run.json", run)

    def stage(phase, command, mounts, folder, *, scoring=False):
        print(now(), task, phase, flush=True)
        record(phase)
        with tempfile.TemporaryDirectory(dir=out) as d:
            work = Path(d)/"work"
            if scoring:
                work.mkdir()
            else:
                shutil.copytree(frozen, work)
            mounts.update({"/work": (work,True), "/output": (folder,True)})
            info = execute(judge if scoring else docker_image, command, mounts,
                           1800 if scoring else seconds)
        run["steps"].append(dict(phase=phase, **info))
        record(phase)
        if info["exit"] or info["timeout"] or info["oom"]:
            code = ("timeout" if info["timeout"] else "oom" if info["oom"] else
                    "infrastructure" if info["exit"] == 125 else "judge_error_or_invalid_output"
                    if scoring else "solver_error")
            record(code)
            raise RuntimeError(f"{phase} failed ({code})\n{info['output'][-2000:]}")
        return info

    with tempfile.TemporaryDirectory(dir=out) as tmp:
        tmp = Path(tmp)
        frozen = tmp/"solution"
        shutil.copytree(solution, frozen)
        if tree(frozen) != files:
            raise ValueError("Source changed while freezing")
        if task == "compression":
            enc, dec = tmp/"enc", tmp/"dec"
            enc.mkdir()
            dec.mkdir()
            stage("encode", ["bash","encode.sh","/data/test/input","/output/archive"],
                  {"/data/test":(data/"test",False)}, enc)
            if set(tree(enc)) != {"archive"}:
                record("invalid_archive")
                raise ValueError("Encoder must output archive only")
            # Copy bytes only. Eliminate metadata and writable state as side channels.
            archive = pred/"archive"
            shutil.copyfile(enc/"archive", archive)
            archive.chmod(0o444)
            os.utime(archive, (0,0))
            stage("decode", ["bash","decode.sh","/input/archive","/output/restored"],
                  {"/input/archive":(archive,False)}, dec)
            if set(tree(dec)) != {"restored"}:
                record("invalid_decode")
                raise ValueError("Decoder must output restored only")
            shutil.copyfile(dec/"restored", pred/"restored")
        else:
            stage("solve", ["bash","run.sh"], inputs(data, test=True), pred)
        record("validating")
        predictions = tree(pred)
        dump(out/"predictions.sha256.json",predictions)
        if tree(frozen) != files or tree(solution) != files or sha(manifest) != run["manifest_sha256"]:
            raise ValueError("Replay inputs changed")
        judge_output = tmp/"judge"
        judge_output.mkdir()
        stage("score", ["python",f"/bench/tasks/{task}/score.py","--root","/data",
                        "--pred","/pred","--out","/output"],
              {f"/bench/tasks/{task}":(adapter,False),"/data":(data,False),
               "/pred":(pred,False),"/solution":(frozen,False)}, judge_output, scoring=True)
        tree(judge_output)
        metrics = json.loads((judge_output/"metrics.json").read_text())
        examples = json.loads((judge_output/"examples.json").read_text())
        if not (isinstance(metrics["metric"], str) and metrics["n"] > 0 and math.isfinite(metrics["score"])):
            raise ValueError("Invalid grade")
        shutil.copytree(judge_output, out, dirs_exist_ok=True)
        dump(out/"metrics.json", metrics)
        dump(out/"examples.json", examples)
        record("scored")
        print(json.dumps({k:metrics[k] for k in ("metric","score","n")}), flush=True)
        return metrics

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task",choices=TASKS)
    for name in ("data","solution","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--image",default=IMAGE)
    p.add_argument("--judge-image")
    p.add_argument("--seconds",type=int,default=TIMEOUT)
    replay(**vars(p.parse_args()))

if __name__=="__main__":
    main()
