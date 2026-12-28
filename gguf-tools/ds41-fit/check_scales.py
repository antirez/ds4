"""Check the closed-form fits and gradients on synthetic data. No GGUF required."""
from pathlib import Path
import tempfile
from types import SimpleNamespace

import numpy as np
import torch

from scales import block_scales, fit, gpu, layer_metric, library


def check_solvers(root):
    # Compare against a literal least-squares problem, including the
    # shrinkage rows. Make the last expert occur only in the held-out tail.
    rng = np.random.default_rng(42)
    n,k,d,ne = 32,2,16,5
    train = n*7//8
    idx = np.array([rng.choice(ne-1,k,replace=False) for _ in range(n)],"i")
    idx[train:,0] = ne-1
    route = rng.uniform(.25,.65,size=(n,k)).astype("f")
    pred = rng.normal(size=(n,k,d)).astype("f")
    target = pred * rng.uniform(.9,1.3,size=ne).astype("f")[idx,None]
    target[train:] *= 10
    design = np.zeros((train,d,ne))
    for t in range(train):
        design[t][:,idx[t]] = (pred[t]*route[t,:,None]).T
    X = design.reshape(-1,ne)
    y = (target[:train]*route[:train,:,None]).sum(1).ravel()
    a = np.linalg.lstsq(X.sum(1,keepdims=True),y,rcond=None)[0][0]
    count = np.bincount(idx[:train].ravel(),minlength=ne)
    penalty = np.square(X).sum(0)*32/np.maximum(count,1)
    penalty[-1] = 1.
    ridge = np.diag(np.sqrt(penalty))
    e = np.linalg.lstsq(np.vstack([X,ridge]),np.r_[y,a*np.sqrt(penalty)],rcond=None)[0]
    got,_ = fit(target,pred,idx,route,ne,["layer","expert"],None,0,root,True,None,1.)
    np.testing.assert_allclose(got["layer"][0,0],a,rtol=1e-6)
    np.testing.assert_allclose(got["expert"][:,0],e,rtol=1e-6)
    print("Layer and expert fits match least squares")


def check(root, lib, ds):
    rng = np.random.default_rng(42)
    n,k,d,h,ne,train = 13,2,64,256,5,11
    # Leave an expert unused, as happens on short calibration streams.
    ids = np.array([rng.choice(ne-1,k,replace=False) for _ in range(n)],"i")
    route = rng.uniform(.25,.65,size=(n,k)).astype("f")
    weight = rng.normal(size=(ne,d,h)).astype("e")
    x = rng.normal(size=(n,k,h)).astype("f")
    target = rng.normal(size=(n,d)).astype("f")
    flags = rng.integers(0,2,size=ne*d).astype(bool)
    pred = np.einsum("tkdh,tkh,tk->tkd",weight[ids].astype("f"),x,route)

    # Reference layer in double precision, differentiating both sets of
    # multipliers independently at the point where they all equal one.
    def tensor(x):
        return torch.tensor(x,dtype=torch.float64)
    gains = torch.ones((ne,d),dtype=torch.float64,requires_grad=True)
    b = torch.ones((ne,d,2),dtype=torch.float64,requires_grad=True)
    w = tensor(weight)*b.repeat_interleave(128,2)
    raw = torch.einsum("tkdh,tkh,tk,tkd->td",w[ids],tensor(x),tensor(route),gains[ids])
    if ds:
        split = rng.uniform(0.,2.,size=(n,24)).astype("f")
        split.tofile(root/"00.split")
        post = tensor(split[:,4:8])
        loss = ((raw-tensor(target))[:,None,:]*post[:,:,None]).square().sum(1)
        loss /= post[:train].square().sum(1).mean()
        metric = layer_metric(None,0,root,True,target,train)
    else:
        # A tiny Q8_0 projection with a separate RMSNorm weight.
        scale = rng.uniform(.1,2,size=d).astype("f")
        projection = rng.integers(-127,128,size=(96,d),dtype="i1")
        with tempfile.TemporaryFile() as f:
            scale.tofile(f)
            for block in projection.reshape(-1,32):
                f.write(np.float16(.125).tobytes()+block.tobytes())
            model = SimpleNamespace(file=f,tensors={
                "blk.0.moe_up_norm.weight": ((d,),0,0,0),
                "blk.0.moe_up_proj.weight": ((d,96),8,0,scale.nbytes)})
            metric = layer_metric(model,0,root,False,target,train)
        def norm(t):
            return t/torch.sqrt(t.square().mean(dim=1,keepdim=True)+1e-5)
        p = tensor(projection)*.125*tensor(scale)
        loss = ((norm(raw)-norm(tensor(target)))@p.T).square()/p.square().sum(0).mean()
    (loss[:train].sum()/2).backward()

    order = np.argsort(ids[:train].ravel()).astype("i")
    offset = np.r_[0,np.cumsum(np.bincount(ids[:train].ravel(),minlength=ne))].astype("i")
    shape = gpu(np.array([d,k],dtype="i"))
    y = torch.empty((n,d),device="mps")
    grad = torch.empty((ne,d),device="mps")
    lib.scaled_sum(gpu(pred),gpu(ids),torch.ones_like(grad),shape,y,threads=n*d)
    error,dy = metric(y)
    lib.scale_gradient(gpu(pred),dy.contiguous(),gpu(order),gpu(offset),shape,grad,threads=ne*d)
    for result,ref in [(y,raw),(error.sum(1),loss.sum(1)),(grad,gains.grad)]:
        rel = torch.linalg.norm(result.cpu()-ref)/torch.linalg.norm(ref)
        assert rel.item()<2e-5,rel.item()

    valid = np.arange(n*k)[None,:]<np.bincount(ids.ravel(),minlength=ne)[:,None]
    pairs = np.argsort(ids.ravel()).astype("i")
    mid = np.zeros((ne,n*k,h),dtype="f")
    mid[valid] = x.reshape(-1,h)[pairs]
    batches = [(0,gpu(weight),flags,[(pairs,valid,gpu(mid))])]
    (_,step),_ = block_scales(metric,pred.sum(1),route,train,ne,batches)
    g = b.grad.numpy().reshape(-1,2)
    expected = -np.sign(np.where(flags[:,None],g,g.sum(1,keepdims=True)))
    np.testing.assert_array_equal(step.reshape(-1,2),expected)
    print("DeepSeek" if ds else "Mistral", "scale gradients match autograd")


if __name__=="__main__":
    with tempfile.TemporaryDirectory() as tmp:
        check_solvers(Path(tmp))
        lib = library()
        for ds in (False,True):
            check(Path(tmp),lib,ds)
