"""Write the rounded scales tested by LAB_SCALES into a new trellis GGUF."""
import argparse
import ctypes
import os
from pathlib import Path
import subprocess
import tempfile

from pack import HERE, ROUTED, TQ2_5, scan


# Reuse the evaluation code, including its half precision rounding and its
# handling of Q2_K blocks. The direction table fits in memory one layer at a time.
def library():
    src = """
    #if defined(__x86_64__) && !defined(__clang__)
    typedef _Float16 __fp16;
    #endif
    #include "rescale.h"
    static fit_scales s;
    void load(const char *dir, int layer, unsigned cols, unsigned rows, unsigned ne) {
        free(s.gain);
        free(s.step);
        s = fit_load_scales(dir,layer,0,ne,rows,cols);
    }
    void apply(unsigned expert, void *data) { fit_apply(&s,expert,data); }
    """
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "rescale.so"
        subprocess.run(["cc", "-O3", "-shared", "-fPIC", "-I", str(HERE), "-o",
                        str(path), "-x", "c", "-"], input=src, text=True, check=True)
        lib = ctypes.CDLL(str(path))
    lib.load.argtypes = [ctypes.c_char_p, ctypes.c_int] + [ctypes.c_uint]*3
    lib.apply.argtypes = [ctypes.c_uint, ctypes.c_void_p]
    lib.load.restype = lib.apply.restype = None
    return lib


def plan(src, scales):
    meta, _, tensors = scan(src)
    variant = meta.get("mistral5.variant", meta["general.architecture"])
    count, shape = {"deepseek41": (40, (2304,5120,384)),
                    "nano": (28, (4096,768,512)),
                    "flash": (36, (7168,1536,512))}[variant]
    jobs = []
    for name, (dims, kind, _, pos) in tensors.items():
        match = ROUTED.fullmatch(name)
        # Mistral's separate next-token predictor wasn't part of the fit.
        if not match or match[2] is None or match[3] != "down":
            continue
        layer = int(match[2])
        if dims != shape or kind != TQ2_5:
            raise ValueError(f"expected a trellis down projection at {name}")
        jobs.append((pos, layer))
    if len(jobs) != count or {f"{i:02d}.scale" for _,i in jobs} != {p.name for p in scales.glob("*.scale")}:
        raise ValueError("the scale directory must match the model's routed layers")
    return shape, sorted(jobs)


def chunks(src, scales):
    (cols, rows, ne), jobs = plan(src, scales)
    stride = cols*rows//256*84
    lib = library()
    with src.open("rb") as f:
        def copy_until(end):
            if f.tell() > end:
                raise ValueError("overlapping or truncated tensors")
            while f.tell() < end:
                data = f.read(min(16 << 20, end-f.tell()))
                if not data:
                    raise EOFError(src)
                yield data

        for pos, layer in jobs:
            yield from copy_until(pos)
            lib.load(os.fsencode(scales), layer, cols, rows, ne)
            buf = ctypes.create_string_buffer(stride)
            for e in range(ne):
                if f.readinto(buf) != stride:
                    raise EOFError(src)
                lib.apply(e, buf)
                yield buf.raw
        yield from copy_until(os.fstat(f.fileno()).st_size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("scales", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    # Publish only a complete file, even if a long write runs out of space.
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        partial = Path(tmp) / "partial"
        with partial.open("xb") as out:
            for chunk in chunks(args.source, args.scales):
                out.write(chunk)
        if partial.stat().st_size != args.source.stat().st_size:
            raise ValueError("incomplete GGUF")
        os.link(partial, args.output)
