"""Build a standalone trellis GGUF using the original and released 2-bit files."""
import argparse
import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile

from layout import (align, read_gguf_string, read_selected_metadata, read_u32,
                    read_u64, skip_gguf_value)

HERE = Path(__file__).resolve().parent
TQ2, TQ2_5 = 128, 129
ROUTED = re.compile(r"(blk\.(\d+)|mtp)\.ffn_(gate|up|down)_exps\.weight")


def scan(path):
    meta, slots, tensors = {}, {}, {}
    with open(path, "rb") as f:
        if f.read(8) != b"GGUF\x03\0\0\0":
            raise ValueError(f"{path}: expected GGUF v3")
        nt = read_u64(f, "tensors")
        for _ in range(read_u64(f, "metadata")):
            key = read_gguf_string(f, "key")
            kind = read_u32(f, "kind")
            if key in ("general.alignment","general.architecture","general.name",
                       "general.source.revision","deepseek41.quantization","mistral5.variant"):
                slots[key] = f.tell()
                meta[key] = read_selected_metadata(f, kind)
            else:
                skip_gguf_value(f,kind)
        for _ in range(nt):
            name = read_gguf_string(f,"name")
            dims = tuple(read_u64(f,"dim") for _ in range(read_u32(f,"ndim")))
            pos = f.tell()
            kind = read_u32(f,"type")
            off = read_u64(f,"offset")
            if name in tensors:
                raise ValueError(f"duplicate tensor {name}")
            tensors[name] = (dims,kind,pos,off)
        base = align(f.tell(), meta.get("general.alignment",32))
    return meta, slots, {k:(d,t,p,base+o) for k,(d,t,p,o) in tensors.items()}


def plan(mx, q2, fit, calibration=None, scratch=None):
    ref, _, native = scan(mx)
    meta, slots, target = scan(q2)
    arch = meta["general.architecture"]
    if arch not in ("deepseek41","mistral5") or native.keys()!=target.keys():
        raise ValueError("incompatible architecture or tensor set")
    for k in ("general.architecture","general.name","general.source.revision","mistral5.variant"):
        if meta.get(k)!=ref.get(k):
            raise ValueError(f"mismatched {k}")
    if arch == "mistral5":
        if fit or not calibration:
            raise ValueError("Mistral 5 needs --calibration-dir with the MXFP4 input traces")
        # Expected up shape and number of projections, including the predictor.
        expected = {"nano": (768,4096,512,58), "flash": (1536,7168,512,74)}.get(meta.get("mistral5.variant"))
        if not expected:
            raise ValueError("unsupported Mistral 5 variant")
    else:
        if calibration:
            raise ValueError("DeepSeek needs --fit, not --calibration-dir")
        expected = (5120,2304,384,120)
    edits, jobs, layers = [], [], {}
    if arch=="deepseek41":
        if not meta.get("general.source.revision") or not fit:
            raise ValueError("DeepSeek needs a matching source revision and calibration directory")
        key="deepseek41.quantization"
        old=meta[key].encode()
        new=b"TQ2 gate/up; TQ2_5 down; Q8_0 attention/shared/head"
        if len(new)>len(old):
            raise ValueError("no room for recipe")
        edits.append((slots[key]+8,new.ljust(len(old))))
    for name,(dims,t,pos,off) in target.items():
        d,nt,_,src=native[name]
        if dims!=d:
            raise ValueError(f"mismatched dimensions for {name}")
        m=ROUTED.fullmatch(name)
        if not m:
            if nt!=t:
                raise ValueError(f"non-routed tensor differs: {name}")
            continue
        down=m[3]=="down"
        if len(d)!=3 or nt!=39 or t!=(10 if down else 16):
            raise ValueError(f"unexpected routed types for {name}: {nt}/{t}")
        cols,rows,experts=d
        shape = (rows,cols,experts) if down else d
        if shape != expected[:3]:
            raise ValueError(f"unexpected expert dimensions for {name}")
        layers.setdefault(m[1],set()).add(m[3])
        n=cols*rows*experts
        if src+n//32*17>mx.stat().st_size or off+n//256*(84 if down else 66)>q2.stat().st_size:
            raise ValueError(f"truncated tensor {name}")
        imp="-"
        if fit:
            idx=f"{int(m[2]):02d}" if m[2] else "mtp"
            imp=fit/(idx+(".down" if down else ".imp"))
            if imp.stat().st_size!=cols*experts*(2 if down else 4):
                raise ValueError(f"invalid calibration size: {imp}")
        elif calibration and not down and m[2]:
            # Use exactly the same four directions as mistral5_convert.
            from mistral5_convert import latent_components
            import numpy as np
            idx=int(m[2])
            values=latent_components(calibration/f"{idx}.act",cols)
            pc=scratch/f"{idx}.pc"
            directions = np.frombuffer(values,"<f4").reshape(4,cols)
            if not np.isfinite(directions).all():
                raise ValueError(f"invalid Mistral calibration for {name}")
            directions.T.tofile(pc)
            imp="pc:"+str(pc)
        jobs.append(f"{src} {off} {cols} {rows} {experts} {int(down)} {imp}\n")
        edits.append((pos,struct.pack("<I",TQ2_5 if down else TQ2)))
    parts = {"gate","up","down"} if fit else {"up","down"}
    if len(jobs) != expected[3] or any(names != parts for names in layers.values()):
        raise ValueError("incomplete set of routed projections")
    if ("mtp" in layers) != (arch == "mistral5"):
        raise ValueError("unexpected set of predictor weights")
    return edits, jobs, expected[:2]


def encoder_source(d,h):
    from prepare import TABLE, DOWN
    src=(HERE.parents[1]/"metal/moe.metal").read_text()
    tables=re.findall(r"static constant \w+ ds4_metal_(?:ksigns_iq2xs|iq2xxs_grid)\[\d+\] = \{.*?\};",src,re.S)
    if len(tables)!=2:
        raise ValueError("IQ2 decoder tables missing")
    def table(name,values):
        return "constant float "+name+"[68]={"+",".join(f"{v:.7f}f" for v in values)+"};"
    return "\n".join([*tables,table("lab_table",TABLE),table("down_table",DOWN),
        "#define LAB_MIXED 1", f"#define LAB_DIM {d}",f"#define LAB_HIDDEN {h}",
        (HERE/"gate.metal").read_text(),(HERE/"down.metal").read_text(),
        (HERE/"refine.metal").read_text()])


def pack(mx,q2,out,fit,calibration):
    if out.exists():
        raise FileExistsError(out)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        tmp=Path(tmp)
        edits,jobs,shape=plan(mx,q2,fit,calibration,tmp)
        enc=tmp/"encode"
        shader=tmp/"encode.metal"
        shader.write_text(encoder_source(*shape))
        subprocess.run(["clang","-O3","-fobjc-arc","-framework","Foundation","-framework",
                        "Metal",HERE/"encode.m","-o",enc],check=True)
        dst=tmp/"partial"
        # APFS shares the unchanged tensors. The input files are never opened for writing.
        subprocess.run(["cp","-c",q2,dst],check=True)
        dst.chmod(0o600)
        with dst.open("r+b") as f:
            for pos,b in edits:
                f.seek(pos)
                f.write(b)
        count=subprocess.check_output([enc,mx,dst,shader],input="".join(jobs).encode())
        if int(count)!=len(jobs) or dst.stat().st_size!=q2.stat().st_size:
            raise RuntimeError("incomplete conversion")
        os.link(dst,out)
    print(f"{out}: {len(jobs)} matrices, {out.stat().st_size} bytes")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("mx","q2","out"):
        p.add_argument(name,type=Path)
    p.add_argument("--fit", type=Path, help="directory of .imp and .down files")
    p.add_argument("--calibration-dir", type=Path, help="DS4_M5_CALIBRATE_DIR with Mistral input traces")
    a=p.parse_args()
    pack(a.mx,a.q2,a.out,a.fit,a.calibration_dir)
