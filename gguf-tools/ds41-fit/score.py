"""Score next-token predictions on fixed ranges of a packed token stream."""
import argparse
import json
from pathlib import Path
import numpy as np


def score(dataset, teacher, student, compact=False, skip=1):
    if dataset:
        if skip!=1:
            raise ValueError("the dataset already specifies its scored ranges")
        n, *ids = map(int, Path(dataset + ".ids").read_text().split())
        ranges = json.loads(Path(dataset + ".json").read_text())
        pos = np.concatenate([np.arange(start, end) for _, start, end in ranges])
        if n!=len(ids) or not len(pos) or len(pos)!=len(np.unique(pos)) or pos.min()<1 or pos.max()>=n:
            raise ValueError("invalid scored positions")
        ids = np.array(ids)
    elif not compact:
        raise ValueError("full logits require a dataset with scored ranges")

    if compact:
        def rows(path):
            a = np.loadtxt(Path(path) / "scores", ndmin=2)
            if a.shape[1]!=3 or not np.isfinite(a).all() or np.any(a[:,2]<0):
                raise ValueError(f"{path}: invalid scores")
            return a
        ref, pred = rows(teacher), rows(student)
        if not np.array_equal(ref[:,0],pred[:,0]):
            raise ValueError("different target tokens")
        if dataset:
            if not np.array_equal(ref[:,0],ids[1:]):
                raise ValueError("scores do not match the dataset")
        else:
            if not 1<=skip<=len(pred):
                raise ValueError("invalid prefix length")
            pos = np.arange(skip,len(pred)+1)
        a,b = ref[pos-1], pred[pos-1]
        print(f"{student} n={len(pos)} mx {a[:,2].mean():.6f} nll {b[:,2].mean():.6f} "
              f"agree {(a[:,1]==b[:,1]).mean():.5f} acc {(b[:,0]==b[:,1]).mean():.5f}")
        return
    vocab = 129280

    def read(directory):
        f = Path(directory) / "39.logits"
        if f.stat().st_size != n * vocab * 4:
            raise ValueError(f"{f}: truncated or unexpected logits")
        return np.memmap(f, mode="r", dtype="<f4", shape=(n, vocab))

    def logp(x):
        x = x - x.max(axis=1, keepdims=True)
        return x - np.log(np.exp(x).sum(axis=1, dtype=np.float64, keepdims=True)).astype("f")

    ref, pred = read(teacher), read(student)
    data = []
    for i in range(0, len(pos), 48):
        j = pos[i:i+48]
        a, b = logp(ref[j-1]), logp(pred[j-1])
        true = np.arange(len(j)), ids[j]
        ta, tb = a.argmax(axis=1), b.argmax(axis=1)
        kl = (np.exp(a) * (a - b)).sum(axis=1, dtype=np.float64)
        data.append(np.column_stack((-a[true], -b[true], kl, ta == tb, tb == ids[j])))
    scores = np.concatenate(data)
    if not np.all(np.isfinite(scores)):
        raise ArithmeticError("nonfinite scores")
    np.savez(Path(student) / "stats.npz", scores=scores, positions=pos, targets=ids[pos])
    print(f"{student} n={len(pos)} mx %.6f nll %.6f kl %.6f agree %.5f acc %.5f" %
          tuple(scores.mean(axis=0)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--compact",action="store_true",help="read LAB_COMPACT scores, omit KL")
    p.add_argument("--skip",type=int,default=1,help="first scored position without a dataset")
    p.add_argument("dataset",nargs="?")
    p.add_argument("teacher")
    p.add_argument("student")
    score(**vars(p.parse_args()))
