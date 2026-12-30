"""Post-hoc control for retrieval using the same raw matrix before pool calibration."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
from score import evaluate, read_scores

def methods(scores, scale, iterations):
    yield "raw", scores
    z = scores.astype(np.float64) * scale
    # For each direction its own query-specific normalizer is a rank invariant.
    yield "inverted_softmax", z-logsumexp(z,axis=0,keepdims=True)-logsumexp(z,axis=1,keepdims=True)
    # Reproduce this participant's shift and finite iteration count exactly.
    s = scores.astype("f") * scale
    s -= s.max(0)
    for _ in range(iterations):
        s -= np.log(np.exp(s).mean(1,keepdims=True).clip(1e-25))
        s -= np.log(np.exp(s).mean(0,keepdims=True).clip(1e-25))
    yield "balanced", s

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw",type=Path,required=True)
    p.add_argument("--owners",type=Path,required=True)
    p.add_argument("--scale",type=float,required=True)
    p.add_argument("--iterations",type=int,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    if args.scale <= 0 or args.iterations <= 0:
        raise ValueError("Positive scale and iterations required")
    owners=json.loads(args.owners.read_text())
    data=dict(scale=args.scale,iterations=args.iterations)
    for name,matrix in methods(read_scores(args.raw),args.scale,args.iterations):
        data[name] = evaluate(matrix,owners)[0]
        print(name,data[name]["score"])
    args.out.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")

if __name__=="__main__":
    main()
