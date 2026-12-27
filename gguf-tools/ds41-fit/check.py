"""Verify the runtime lookup tables against the scalar encoder recurrence.

Run on the build host with python3 check.py. Supplying the released Q2 and
trellis GGUFs also verifies layout and a sample of every routed tensor.
"""
import argparse
import ctypes
import math
from pathlib import Path
import random
import struct
import subprocess
import tempfile

from pack import HERE, ROUTED, TQ2, TQ2_5, scan
from prepare import TABLE, DOWN


def levels(bits, down):
    state = 0
    for i in range(16):
        n = 3 if down and i%2 else 2
        sym = bits & ((1<<n)-1)
        if down:
            base = 0 if i==0 else (4+8*state if i%2 else 36+4*state)
            state = sym
        else:
            base = 0 if i==0 else 4+4*state
            state = (state%4)*4+sym
        yield (DOWN if down else TABLE)[base+sym]
        bits >>= n


def check_tables():
    source = """
    #include "metal/trellis.h"
    void decode(unsigned lo, unsigned hi, int down, float *out) {
        for (int i=0; i<16; i++)
            out[i] = down ? ds4_tq25[ds4_tq25_index(lo,hi,i)] :
                            ds4_tq2[ds4_tq2_index(lo,i)];
    }
    """
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp)/"decode.so")
        subprocess.run(["cc","-x","c","-std=c99","-shared","-fPIC","-O2","-I",
                        HERE.parents[1],"-o",path,"-"],input=source.encode(),check=True)
        fn = ctypes.CDLL(path).decode
        fn.argtypes = [ctypes.c_uint,ctypes.c_uint,ctypes.c_int,ctypes.POINTER(ctypes.c_float)]
        fn.restype = None
        values = (ctypes.c_float*16)()
        rng = random.Random(173)
        for down in (False,True):
            n = 40 if down else 32
            words = [0,(1<<n)-1]+[1<<i for i in range(n)]
            words.extend(rng.getrandbits(n) for _ in range(10000))
            for bits in words:
                fn(bits&0xffffffff,bits>>32,down,values)
                if bytes(values) != struct.pack("16f",*levels(bits,down)):
                    raise ValueError(f"decoder mismatch at {bits:x}, down={down}")
        print("Decoder matches the scalar recurrence")


def check_files(base, mixed):
    a, _, q = scan(base)
    b, _, t = scan(mixed)
    a.pop("deepseek41.quantization",None)
    b.pop("deepseek41.quantization",None)
    if a != b or q.keys()!=t.keys() or base.stat().st_size != mixed.stat().st_size:
        raise ValueError("model or file layout mismatch")
    counts = {}
    with base.open("rb") as src, mixed.open("rb") as dst:
        for name,(dims,kind,pos,start) in q.items():
            m = ROUTED.fullmatch(name)
            down = m and m[3]=="down"
            expected = (TQ2_5 if down else TQ2) if m else kind
            if (dims,expected,pos,start) != t[name]:
                raise ValueError(f"layout mismatch in {name}")
            if not m:
                continue
            n = dims[0]*dims[1]*dims[2]//256
            stride = 84 if down else 66
            row = counts.setdefault(m[3],[0,0])
            for i in [0,n//3,2*n//3,n-64]:
                src.seek(start+i*stride)
                dst.seek(start+i*stride)
                for j in range(64):
                    before,after = src.read(stride),dst.read(stride)
                    d, = struct.unpack_from("<e",after,80 if down else 0)
                    if not math.isfinite(d) or (d == 0 and math.copysign(1,d) < 0):
                        raise ValueError(f"bad marker in {name}")
                    if d < 0:
                        if down and not -math.inf < struct.unpack_from("<e",after,82)[0] < 0:
                            raise ValueError(f"bad second scale in {name}")
                        row[1] += 1
                    elif before != after:
                        raise ValueError(f"fallback bytes changed in {name}")
                    row[0] += 1
    if not counts or any(v==0 for n,v in counts.values()):
        raise ValueError("missing trellis blocks")
    for group,(n,v) in counts.items():
        print(f"{group} {v}/{n} trellis blocks in sample")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--files",nargs=2,type=Path,metavar=("Q2","TRELLIS"))
    a=p.parse_args()
    check_tables()
    if a.files:
        check_files(*a.files)
