"""Report paired changes. Resample whole passages, never individual tokens."""
import argparse
import json
from pathlib import Path
import numpy as np


def report(args):
    groups = []
    rng = np.random.default_rng(20261222)
    for name in args.datasets:
        def read(tag):
            return np.load(args.out / f"{name}.{tag}" / "stats.npz")
        a,b = read(args.reference),read(args.candidate)
        for k in ("positions","targets"):
            np.testing.assert_array_equal(a[k],b[k])
        np.testing.assert_array_equal(a["scores"][:,0],b["scores"][:,0])
        pos = a["positions"]
        for tag,start,end in json.loads((args.sets/f"{name}.json").read_text()):
            keep = (pos>=start) & (pos<end)
            if not keep.any():
                continue
            x,y = a["scores"][keep],b["scores"][keep]
            groups.append((tag,len(x),x.sum(0),y.sum(0)))
            if args.details:
                print(tag, len(x), *(f"{v:+.6f}" for v in (y-x).mean(0)[1:4]))
    n = np.array([g[1] for g in groups])
    a,b = (np.stack([g[k] for g in groups]) for k in (2,3))
    print(f"{len(n)} passages, {n.sum()} scored tokens")
    for label,totals in zip([args.reference,args.candidate],[a,b]):
        mx,nll,kl,same,acc = totals.sum(0)/n.sum()
        print(f"{label} mx={mx:.6f} nll={nll:.6f} ppl={np.exp(nll):.5f} "
              f"kl={kl:.6f} top1={same:.5f} accuracy={acc:.5f}")
    sample = rng.integers(len(n),size=(20000,len(n)))
    delta = (b-a)[sample].sum(1)/n[sample].sum(1,keepdims=True)
    for j,k in enumerate(["nll","kl","top1","accuracy"],start=1):
        diff = (b-a)[:,j]
        wins = (diff<0 if j<3 else diff>0).sum()
        low,high = np.percentile(delta[:,j],[2.5,97.5])
        print(f"{k} {diff.sum()/n.sum():+.6f} [{low:+.6f}, {high:+.6f}], improved on {wins}/{len(n)}")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference")
    p.add_argument("candidate")
    p.add_argument("datasets",nargs="+")
    p.add_argument("--out",type=Path,default=Path("out"))
    p.add_argument("--sets",type=Path,default=Path("sets"))
    p.add_argument("--details",action="store_true")
    report(p.parse_args())
