"""Build the optional CUDA Mistral 5 Flash proposal head from a Q8_0 LM head.

The base model still verifies every proposal using the complete vocabulary.
Run with NumPy installed, from any working directory.
"""
import argparse
from pathlib import Path
import struct
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).parent / "ds41-fit"))
from pack import scan

def build(source, dest):
    (dim, vocab), kind, _, pos = scan(source)[2]["output.weight"]
    if (kind, dim, vocab) != (8, 5632, 262144):
        raise ValueError("expected Flash Q8_0 output.weight")
    dtype = np.dtype([("scale", "<f2"), ("codes", "i1", (32,))])
    weight = np.memmap(source, dtype=dtype, offset=pos, shape=(vocab, dim // 32), mode="r")
    def batches():
        for start in range(0, vocab, 4096):
            w = weight[start:start+4096]
            yield (w["codes"] * w["scale"].astype(np.float32)[..., None]).reshape(-1, dim)

    # Center only the covariance. The constant shift cancels in ranking.
    gram = np.zeros((dim, dim), np.float32)
    total = np.zeros(dim, np.float64)
    for x in batches():
        gram += x.T @ x
        total += x.sum(0, dtype=np.float64)
    gram -= np.outer(total / vocab, total)
    print("Computing principal components", flush=True)
    values, vectors = np.linalg.eigh(gram)
    basis = np.ascontiguousarray(vectors[:, -256:])
    print(f"Projection retains {values[-256:].sum()/values.sum():.1%} of centered weight variance", flush=True)
    with dest.open("xb") as f:
        f.write(struct.pack("<8sQQ", b"M5PCA001", source.stat().st_size, pos))
        f.write(weight[0, 0].tobytes())
        basis.T.astype("<f2").tofile(f)
        for x in batches():
            (x @ basis).astype("<f2").tofile(f)
    print(dest, dest.stat().st_size)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    build(args.source, args.dest)
