"""Replay the same solution separately for each SEVIR time offset, then pool counts."""
from argparse import ArgumentParser
from pathlib import Path
import json
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))

from hlbench.box import tree
from hlbench.evaluate import replay
from hlbench.report import verify_replay

def main():
    cli=ArgumentParser(description=__doc__)
    for key in ("datasets","cache","solution","out"):
        cli.add_argument("--"+key,type=Path,required=True)
    cli.add_argument("--scale",default="full-test",choices=["full-test","full"])
    cli.add_argument("--image",default="hlbench:1")
    cli.add_argument("--seconds",type=int,default=3600)
    a=cli.parse_args()
    initial=tree(a.solution)
    folders=[]
    metrics=[]
    for fold in range(3):
        root=a.datasets/(a.scale+str(fold))
        if not (root/"manifest.json").is_file():
            cmd=[sys.executable, str(HERE/"prepare.py"), "--scale", a.scale, "--cache", a.cache,
                 "--root",root,"--fold",str(fold)]
            if fold:
                cmd.extend(["--reuse-labeled",folders[0]])
            subprocess.run(cmd,check=True)
        m=json.loads((root/"manifest.json").read_text())
        if m["scale"] != a.scale or m["fold"] != fold or len(m["splits"]["test"]) != 4053:
            raise ValueError("Unexpected data protocol")
        if fold:
            for s in ["train","dev"]:
                if m["splits"][s] != first["splits"][s]:
                    raise ValueError(f"Different {s} across folds")
        else:
            first=m
        folders.append(root)
        out=a.out/f"fold{fold}"
        if not (out/"metrics.json").is_file():
            replay("rain",root,a.solution,out,image=a.image,seconds=a.seconds)
        verify_replay(out, {"files_sha256":initial})
        if (out/"manifest.json").read_bytes() != (root/"manifest.json").read_bytes():
            raise ValueError("Prepared data differ from saved evaluation")
        metrics.append(out/"metrics.json")
    if len({json.loads((path.parent/"run.json").read_text())["solver_image"] for path in metrics})!=1:
        raise ValueError("Use a consistent solver image across folds")
    subprocess.run([sys.executable,str(HERE/"score.py"),"--aggregate",*metrics,"--out",a.out],check=True)

if __name__=="__main__":
    main()
