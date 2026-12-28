"""Prepare the scratch Metal evaluator for a 16-state 2-bit experiment.

Only LAB_NATIVE runs use the new codebook. Positive block scales in regular
IQ2 blocks always keep the original decoder. Do not write this representation
to a GGUF under the IQ2 type code.
"""
from pathlib import Path
import argparse
import re
import numpy as np
from layout import layout, D, E

HERE = Path(__file__).resolve().parent
# Four initial levels and four successor levels per previous symbol.
# Learned by alternating optimal paths and centroid updates on Gaussian data.
TABLE = [
    -1.31610, -0.30397,  0.43463,  1.42808,
     0.24220,  1.17941, -0.52058, -1.52339,
     1.75592, -0.26861, -1.15376,  0.54369,
    -0.58660,  0.19890,  0.94545, -1.89113,
    -0.31458,  0.46010,  1.43415, -1.22833,
     0.22985, -0.53847,  1.16310, -1.60344,
    -1.17208,  1.68328,  0.59061, -0.22246,
     2.03734, -0.82437, -0.03206,  0.76737,
    -0.19864,  1.07499,  0.33520, -1.02361,
    -0.55575,  0.27665, -1.62804,  1.26719,
     0.10820, -0.71419,  1.93707,  0.90587,
     0.58564, -2.39503, -0.18604, -1.01516,
     1.12584, -1.39703,  0.16759, -0.50415,
     2.58369,  0.14139,  0.98824, -0.69559,
    -1.03689,  0.60874, -0.17050,  1.63302,
    -1.66989, -0.65392,  1.01775,  0.09183,
    -0.98017, -0.14582, -2.24266,  0.65498,
]


DECODER = """
    if (float(xb->d)<0) {
        const float gain = -float(xb->d);
        uint code = uint(xb->qs[2*il]) | (uint(xb->qs[2*il+1])<<16);
        uint base = 0;
        for (int k = 0; k < 16; ++k) {
            uint state = code & 3;
            reg[k/4][k%4] = gain * lab_table[base+state];
            code >>= 2;
            base = 4+4*((k==0 ? 0 : (base-4)%16)+state);
        }
        return;
    }
"""


DOWN = [
    -1.45961, -0.43115,  0.42657,  1.47604,
     0.87585, -0.63523, -2.04037, -0.14965,
     0.18229,  0.52437, -1.17646,  1.40182,
     0.35694,  2.53063, -1.43778, -0.90229,
     0.85460, -0.48804,  1.50853, -0.11502,
    -0.42197,  1.01095,  0.40759, -1.59024,
    -0.93892,  0.01439, -2.57535,  1.93287,
     0.09393,  1.66801, -0.56303, -1.01386,
    -0.19821,  1.03794, -1.72592,  0.56636,
     0.36670, -0.50405,  1.46257, -1.31737,
    -0.97861, -0.19004,  0.51764,  1.29970,
    -0.78520,  0.06118,  0.80069,  2.55613,
     0.21812, -0.65817, -1.52226,  1.21487,
    -0.22456,  0.62503, -0.94743, -2.46290,
     0.92604, -1.78654,  0.02351,  1.97223,
    -1.71701,  1.75593, -0.39659,  0.50991,
    -1.13031,  0.88106, -0.52144,  0.07541,
]

DOWN_DECODER = """
    if (float(xb->d)<0) {
        const float gain = -(il<8 ? float(xb->d) : float(xb->dmin));
        device const uchar *p = (device const uchar *)xb + il*5;
        uint word = uint(p[0]) | (uint(p[1])<<8) | (uint(p[2])<<16) | (uint(p[3])<<24);
        uint prev=0;
        for (int k = 0; k < 16; k++) {
            if (k==13) word=uint(p[4]);
            uint state=word & (k&1?7:3);
            reg[k/4][k%4] = gain * down_table[(k==0?0:k&1?4+8*prev:36+4*prev)+state];
            word >>= (k&1)?3:2;
            prev=state;
        }
        return;
    }
"""

def prepare(mx, q2, out, mixed, imatrix):
    out.mkdir(exist_ok=True,parents=True)
    revision, offsets = layout(mx, True)
    if revision != layout(q2, False)[0]:
        raise ValueError("the two GGUFs need the same revision")
    parts = 3 if imatrix else 2
    np.array([[offsets[i,j][0] for j in range(parts)] for i in range(40)],"<u8").tofile(out/"offsets")
    codebook = "constant float lab_table[68] = {" + ",".join(f"{v:.7f}f" for v in TABLE) + "};\n"
    src = (HERE.parents[1] / "metal/moe.metal").read_text()
    other = "constant float down_table[68] = {" + ",".join(f"{v:.7f}f" for v in DOWN) + "};\n"
    i = src.index("void dequantize_q2_K(")
    j = src.rindex("template",0,i)
    k = src.index("{",i)+1
    src = src[:j]+other+src[j:k]+DOWN_DECODER+src[k:]
    i = src.index("void dequantize_iq2_xxs(")
    j = src.rindex("template",0,i)
    k = src.index("{",i)+1
    (out/"moe.metal").write_text(src[:j]+codebook+src[j:k]+DECODER+src[k:])
    tables = re.findall(r"static constant \w+ ds4_metal_(?:ksigns_iq2xs|iq2xxs_grid)\[\d+\] = \{.*?\};", src, re.S)
    assert len(tables)==2
    encoder = (HERE / "gate.metal").read_text()
    if mixed:
        encoder = "#define LAB_MIXED 1\n" + encoder
    if imatrix:
        from glm53_quantize import Imatrix
        importances = Imatrix(imatrix, np)
        for i in range(40):
            v = importances.entries[f"blk.{i}.ffn_down_exps.weight"].reshape(E,2304)
            avg = v.mean()
            w = ((v + .001*avg)/(v.mean(1,keepdims=True) + .001*avg)).astype("<f2")
            if not np.isfinite(w).all():
                raise ValueError(f"invalid down importance at layer {i}")
            w.tofile(out / f"{i:02d}.down")
        encoder += other + (HERE / "down.metal").read_text()
    (out / "encode.metal").write_text("\n".join(tables)+"\n"+codebook+encoder)


def importance(folder,l):
    import torch
    def upload(a):
        return torch.from_numpy(a).to("mps")
    root = str(folder / f"{l:02d}")
    x = np.fromfile(root+".norm","<f4").reshape(-1,D)
    ids = np.fromfile(root+".ids","<i4").reshape(len(x),6)
    weight = np.fromfile(root+".weights","<f4").reshape(len(x),6)
    w = np.zeros((len(x),E),"f")
    np.put_along_axis(w,ids,weight,axis=1)
    w = upload(w)
    x = upload(x).square()
    avg = x.mean(0)
    # Back off to the whole layer on infrequent experts.
    v = (w.mT@x+8*avg)/(w.sum(0)[:,None]+8)
    return (v/v.mean(1,keepdim=True).clamp(min=1e-9)).contiguous()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mx")
    p.add_argument("q2")
    p.add_argument("out", type=Path)
    p.add_argument("--calibration", type=Path, help="directory of captured routes and inputs")
    p.add_argument("--mixed", action="store_true", help="keep IQ2 on blocks with lower error")
    p.add_argument("--imatrix", help="also fit mixed down projections with this importance file")
    args = p.parse_args()
    prepare(args.mx, args.q2, args.out, args.mixed, args.imatrix)
    if args.calibration:
        for i in range(40):
            v = importance(args.calibration, i).cpu().numpy()
            if not np.isfinite(v).all():
                raise ValueError(f"invalid gate/up importance at layer {i}")
            v.tofile(args.out / f"{i:02d}.imp")
