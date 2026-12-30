"""Fit corrections on replayed expert inputs. No weights are ever opened for writing."""
import argparse
import math
from pathlib import Path
import re
import time

import numpy as np
import torch
from pack import HERE, ROUTED, TQ2, TQ2_5, scan


def library():
    metal = HERE.parents[1] / "metal"
    tables = re.findall(r"static constant \w+ ds4_metal_(?:ksigns_iq2xs|iq2xxs_grid)\[\d+\] = \{.*?\};",
                        (metal / "moe.metal").read_text(), re.S)
    assert len(tables) == 2
    return torch.mps.compile_shader("\n".join(["#include <metal_stdlib>", "using namespace metal;",
        *tables, (metal / "trellis.h").read_text(), (HERE / "unpack.metal").read_text()]))


class Model:
    def __init__(self, path, lib):
        self.meta, _, self.tensors = scan(path)
        self.file = path.open("rb")
        self.lib = lib

    def matrix(self, layer, kind, first, count, record=False):
        name = f"blk.{layer}.ffn_{kind}_exps.weight"
        (cols, rows, experts), fmt, _, off = self.tensors[name]
        assert first+count <= experts
        n = rows*cols
        stride = n//256 * {39:136, TQ2:66, TQ2_5:84}[fmt]
        self.file.seek(off+first*stride)
        page = np.fromfile(self.file, np.uint8, count*stride)
        if page.size != count*stride:
            raise EOFError(name)
        data = torch.from_numpy(page).to("mps")
        w = torch.empty((count, rows, cols), device="mps", dtype=torch.float16)
        fn = {39:self.lib.native_weights, TQ2:self.lib.up_weights, TQ2_5:self.lib.down_weights}[fmt]
        fn(data, w, threads=n*count//(2 if fmt==39 else 16))
        if record:
            return w,(page.reshape(-1,84)[:,81]&128)!=0
        return w


def routes(root, layer, ds, cols, ne):
    def load(ext, dtype):
        fname = f"{layer:02d}.{ext}" if ds or ext != "act" else f"{layer}.act"
        return np.fromfile(root / fname, dtype)
    x = load("norm" if ds else "act", np.float32).reshape(-1,cols)
    idx = load("ids", np.int32).reshape(len(x),-1)
    w = load("weights", np.float32).reshape(idx.shape)
    if idx.min() < 0 or idx.max() >= ne or not np.isfinite(x).all() or not np.isfinite(w).all():
        raise ValueError(f"{layer}: invalid inputs")
    if len(idx)<8 or idx.shape[1] != (6 if ds else 10):
        raise ValueError(f"{layer}: unexpected trace dimensions {idx.shape}")
    return x, idx, w


def replay(mx, tq, layer, ds, x, idx, batches=None):
    # Gather tokens for contiguous batches of experts. Padding is per
    # batch, and split hot experts into short runs to bound scratch size.
    nt, k = idx.shape
    cols, hidden, ne = tq.tensors[f"blk.{layer}.ffn_up_exps.weight"][0]
    x = torch.from_numpy(x).to("mps")
    order = np.argsort(idx.ravel(),kind="stable")
    starts = np.r_[0,np.cumsum(np.bincount(idx.ravel(),minlength=ne))]
    outputs = [np.zeros((nt*k,cols),dtype=np.float32) for _ in range(2)]
    batch = min(64, (320<<20)//(cols*hidden*2))
    for base in range(0,ne,batch):
        end = min(base+batch,ne)
        edges = starts[base:end+1]
        sizes = np.diff(edges)
        depth = min(256, int(sizes.max()))
        if not depth:
            continue
        chunks = []
        for start in range(0,int(sizes.max()),depth):
            n = min(depth,int(sizes.max())-start)
            valid = np.arange(start,start+n) < sizes[:,None]
            pairs = order[np.where(valid,edges[:-1,None]+np.arange(start,start+n),0)]
            tokens = torch.from_numpy(pairs.ravel()//k).to("mps")
            chunks.append((pairs[valid], valid, x.index_select(0,tokens).view(end-base,n,cols)))
        for model, out in zip((mx,tq),outputs):
            up = model.matrix(layer,"up",base,end-base)
            if ds:
                gate = model.matrix(layer,"gate",base,end-base)
            record = model is tq and batches is not None
            down = model.matrix(layer,"down",base,end-base,record)
            if record:
                down, signs = down
                saved = []
                batches.append((base,down,signs,saved))
            for pairs, valid, inp in chunks:
                def mul(a,b):
                    return torch.bmm(a,b.transpose(1,2).float())
                u = mul(inp,up)
                if ds:
                    g = mul(inp,gate).clamp_max(10.)
                    mid = torch.nn.functional.silu(g)*u.clamp(-10.,10.)
                else:
                    mid = (16*torch.tanh(u/16)).relu().square()
                if record:
                    saved.append((pairs,valid,mid))
                out[pairs] = mul(mid,down).cpu().numpy()[valid]
            del up, down
            if ds:
                del gate
    return [v.reshape(nt,k,cols) for v in outputs]


def experts(pred,target,idx,ne,a):
    # Solve jointly. The output being matched is a sum, so co-activated
    # experts contribute cross terms. No need for a giant sparse design
    # matrix. Accumulate at most K x K dot products per token.
    gram = np.zeros((ne,ne),dtype=np.float64)
    rhs = np.zeros(ne,dtype=np.float64)
    for i in range(0,len(idx),128):
        r = idx[i:i+128]
        x = pred[i:i+128]
        np.add.at(gram,(r[:,:,None],r[:,None,:]),x@x.transpose(0,2,1))
        np.add.at(rhs,r,np.einsum("tkd,td->tk",x,target[i:i+128]))
    # Shrink an expert with few examples towards the layer solution. If
    # an expert never fires the observations cannot constrain its scale.
    exposure = np.bincount(idx.ravel(),minlength=ne)
    diag = np.diag(gram)
    penalty = np.maximum(diag,diag.mean()*1e-8)*32/np.maximum(exposure,1)
    return np.linalg.solve(gram+np.diag(penalty),rhs+penalty*a).clip(.5,1.5).astype("f")


def mistral_metric(model, layer):
    # Squared distance after Mistral's RMSNorm and Q8_0 projection.
    # Combine the learned norm weights with the projection and do the
    # large matrix product once. The shared path cancels at fixed input.
    def tensor(name, kind):
        dims, fmt, _, off = model.tensors[f"blk.{layer}.moe_up_{name}.weight"]
        if fmt != kind:
            raise ValueError(f"unexpected {name} type {fmt}")
        model.file.seek(off)
        return dims
    d, = tensor("norm",0)
    weight = np.fromfile(model.file,"<f4",d)
    cols, rows = tensor("proj",8)
    assert cols == d and d%32 == 0
    q = np.fromfile(model.file,np.uint8,rows*d//32*34).reshape(rows,-1,34)
    p = q[:,:,:2].copy().view("<f2").astype("f")*q[:,:,2:].view("i1")
    proj = torch.from_numpy(p.reshape(rows,d)*weight).to("mps")
    gram = proj.T @ proj
    return gram/gram.diagonal().mean()


def gpu(a):
    return torch.from_numpy(np.ascontiguousarray(a)).to("mps")


def layer_metric(mx,layer,trace,ds,target,train):
    t = gpu(target)
    n = len(target)
    if ds:
        # The four post coefficients multiply this contribution when
        # writing it back to the four residual streams.
        split = np.fromfile(trace/f"{layer:02d}.split","<f4").reshape(n,24)
        w = gpu(np.square(split[:,4:8]).sum(axis=1,keepdims=True))
        w = w/w[:train].mean()
        def metric(y):
            return (y-t).square()*w, w*(y-t)
    else:
        gram = mistral_metric(mx,layer)
        def rms(x):
            return torch.rsqrt(x.square().mean(dim=1,keepdim=True)+1e-5)
        t = t*rms(t)
        def metric(y):
            r = rms(y)
            z = y*r
            diff = z-t
            u = diff @ gram
            # Backpropagate through RMSNorm.
            return diff*u, r*(u-z*(z*u).mean(dim=1,keepdim=True))

    return metric


def block_scales(metric,total,w,train,ne,batches,fraction=1.):
    # One signed gradient step from the original TQ scales. A separate
    # update for each half of a trellis block. Retained Q2_K blocks have
    # a shared gain and offset, so take a common step for the two halves.
    n,k = w.shape
    d = total.shape[1]
    h = batches[0][1].shape[2]
    base = gpu(total)
    error, dy = metric(base)
    grad = dy.cpu().numpy()
    grad[train:] = 0
    updates = np.zeros((ne,d,h//128),dtype="i1")
    change = np.zeros((n*k,d),dtype="f")
    for start, weight, trellis, chunks in batches:
        # Chain rule for a scale multiplier on W: sum(W * dL/dW)
        # within the block. The held out pairs have zero gradient.
        dw = None
        for pairs, valid, mid in chunks:
            err = np.zeros((*valid.shape,d),dtype="f")
            err[valid] = grad[pairs//k]*w.ravel()[pairs,None]
            g = torch.bmm(gpu(err).transpose(1,2),mid)
            dw = g if dw is None else dw+g
        g = (weight*dw).view(-1,2,128).sum(2)
        step = -torch.where(gpu(trellis[:,None]),g,g.sum(1,keepdim=True)).sign()
        updates[start:start+len(weight)] = step.to(torch.int8).cpu().numpy().reshape(len(weight),d,-1)
        # With the input fixed the sum changes linearly along this
        # direction. Try step sizes without replaying the entire model.
        delta = (weight.view(-1,128)*step.view(-1,1)).view_as(weight)
        for pairs, valid, mid in chunks:
            out = torch.bmm(mid,delta.transpose(1,2)).cpu().numpy()[valid]
            change[pairs] = out*w.ravel()[pairs,None]
        del g, dw, delta
    direction = gpu(change.reshape(n,k,d).sum(1))
    train0 = error[:train].mean().item()
    hold0 = error[train:].mean().item()
    best = (1., 1., 0.)
    for lr in (.001,.002,.004,.008,.016,.032,.064):
        loss,_ = metric(base+lr*direction)
        a,b = loss[:train].mean().item()/train0,loss[train:].mean().item()/hold0
        if not np.isfinite(a+b):
            raise ValueError("nonfinite block loss")
        if a<1 and b<best[0]:
            best = (b,a,lr)
    b,a,lr = best
    if fraction != 1.:
        lr *= fraction
        loss,_ = metric(base+lr*direction)
        a,b = loss[:train].mean().item()/train0,loss[train:].mean().item()/hold0
    return (lr,updates), [lr,a,b]


def row_scales(lib,metric,pred,idx,train,prior):
    # Train just the scales. Routes and inputs come from MXFP4. Before
    # activation rounding all other branches cancel in the layer error.
    n,k,d = pred.shape
    ne = len(prior)
    p,ids = map(gpu,(pred,idx))
    pairs = idx[:train].ravel()
    order = gpu(np.argsort(pairs,kind="stable").astype("i"))
    offset = gpu(np.r_[0,np.cumsum(np.bincount(pairs,minlength=ne))].astype("i"))
    shape = gpu(np.array([d,k],dtype="i"))
    gain = gpu(np.broadcast_to(prior[:,None],(ne,d)).copy())
    grad, y = torch.empty_like(gain), torch.empty((n,d),device="mps")
    m, v = torch.zeros_like(gain), torch.zeros_like(gain)
    best, scores = None, []
    # Small Adam steps from the joint expert fit. Select the
    # stopping point on the reserved calibration tail, never on test text.
    for step in range(13):
        lib.scaled_sum(p,ids,gain,shape,y,threads=n*d)
        losses, dy = metric(y)
        if step in (0,1,2,4,8,12):
            a = losses[:train].mean().item()
            b = losses[train:].mean().item()
            if not np.isfinite(a+b):
                raise ValueError("nonfinite row loss")
            scores.append((a,b))
            if best is None or b < best[0]:
                best = (b,step,gain.clone())
        if step == 12:
            break
        lib.scale_gradient(p,dy.contiguous(),order,offset,shape,grad,threads=ne*d)
        m = .9*m+.1*grad
        v = .99*v+.01*grad.square()
        lr = .008*math.sqrt(1-.99**(step+1))/(1-.9**(step+1))
        gain -= lr*m/(v.sqrt()+1e-12)
    _, step, result = best
    a,b = scores[0]
    return result.cpu().numpy(), [step]+[z for x,y in scores[1:] for z in (x/a,y/b)]


def fit(ref, pred, idx, w, ne, modes, mx,layer,trace,ds,batches,fraction):
    # One common factor minimizes ||sum(w*ref) - a sum(w*pred)||^2.
    ref *= w[...,None]
    pred *= w[...,None]
    target = ref.sum(axis=1)
    total = pred.sum(axis=1)
    n = len(idx)
    train = n*7//8
    dot = lambda a,b: np.einsum("ij,ij->i", a,b,dtype=np.float64)
    num, den = dot(target,total), dot(total,total)
    a = num[:train].sum()/den[:train].sum()
    if not .25 < a < 2:
        raise ValueError(f"{layer}: invalid multiplier {a}")
    answers = {"layer":np.array([[a]],dtype="f")}
    if "expert" in modes or "grad" in modes:
        e = experts(pred[:train],target[:train],idx[:train],ne,a)
        answers["expert"] = e[:,None]
    stats = {}
    for label,sl in [("train",slice(None,train)),("held",slice(train,None))]:
        norms = dot(target[sl],target[sl]).sum()
        loss = lambda y: np.square(y-target[sl]).sum(dtype="d")/norms
        stats[label] = [loss(total[sl]),loss(a*total[sl])]
        if "expert" in answers:
            stats[label].append(loss(np.einsum("tkd,tk->td",pred[sl],e[idx[sl]])))
    if "grad" in modes or "block" in modes:
        metric = layer_metric(mx,layer,trace,ds,target,train)
    if "block" in modes:
        answers["block"], stats["block"] = block_scales(metric,total,w,train,ne,batches,fraction)
    if "grad" in modes:
        answers["grad"], stats["grad"] = row_scales(mx.lib,metric,pred,idx,train,e)
    check = trace/f"{layer:02d}.check"
    if check.exists():
        actual = np.fromfile(check,"<f4").reshape(8,-1)
        replay_error = np.linalg.norm(actual-target[:8])/np.linalg.norm(actual)
        if not np.isfinite(replay_error):
            raise ValueError(f"{layer}: invalid reference replay")
        stats['replay'] = [replay_error]
    return answers, stats


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    for name in ("mx","tq","trace","out"):
        arg.add_argument(name,type=Path)
    arg.add_argument("--layers",type=int,nargs="+")
    arg.add_argument("--modes",nargs="+",choices=["layer","expert","grad","block"],default=["layer"])
    arg.add_argument("--block-fraction",type=float,default=1.,
                     help="fraction of the selected block step to apply")
    a = arg.parse_args()
    if not 0 < a.block_fraction <= 1 or (a.block_fraction!=1 and "block" not in a.modes):
        arg.error("--block-fraction requires block mode and a value in (0,1]")
    lib = library()
    mx, tq = Model(a.mx,lib), Model(a.tq,lib)
    for k in ("general.architecture","general.name","general.source.revision","mistral5.variant"):
        if mx.meta.get(k)!=tq.meta.get(k):
            raise ValueError(f"mismatched {k}")
    if tq.meta["general.architecture"] not in ("mistral5","deepseek41"):
        raise ValueError("expected DeepSeek V4.1 Flash or Mistral 5")
    ds = tq.meta["general.architecture"]=="deepseek41"
    layers = sorted(int(m[2]) for name in tq.tensors if (m:=ROUTED.fullmatch(name)) and m[2] and m[3]=="up")
    for mode in a.modes:
        (a.out/mode).mkdir(exist_ok=True,parents=True)
    for layer in a.layers or layers:
        start = time.monotonic()
        cols, _, ne = tq.tensors[f"blk.{layer}.ffn_up_exps.weight"][0]
        for kind in (["gate"] if ds else [])+["up","down"]:
            name=f"blk.{layer}.ffn_{kind}_exps.weight"
            expected = TQ2_5 if kind=="down" else TQ2
            if (mx.tensors[name][1]!=39 or tq.tensors[name][1]!=expected
                    or mx.tensors[name][0]!=tq.tensors[name][0]):
                raise ValueError(f"incompatible routed tensor {name}")
        x, idx, w = routes(a.trace,layer,ds,cols,ne)
        batches = [] if "block" in a.modes else None
        ref, pred = replay(mx,tq,layer,ds,x,idx,batches)
        ans, loss = fit(ref,pred,idx,w,ne,a.modes,mx,layer,a.trace,ds,batches,a.block_fraction)
        for mode in a.modes:
            if mode=="block":
                lr,steps = ans[mode]
                with (a.out/mode/f"{layer:02d}.scale").open("wb") as file:
                    np.array([lr],"<f4").tofile(file)
                    steps.tofile(file)
                continue
            values = ans[mode].astype("<f4")
            if not np.isfinite(values).all() or values.min()<=0:
                raise ValueError(f"Bad scales at layer {layer}")
            values.tofile(a.out/mode/f"{layer:02d}.scale")
        fields = [k+"="+",".join(f"{z:.7g}" for z in v) for k,v in loss.items()]
        print(layer, f"{time.monotonic()-start:.2f}s",f"gain={ans['layer'][0,0]:.7g}",*fields,flush=True)
        del ref,pred,batches,ans
        torch.mps.empty_cache()


if __name__=="__main__":
    main()
