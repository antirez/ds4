"""Verify Metal's mixed blocks against independent CPU decoding and path costs."""
import argparse
from pathlib import Path
import re
import numpy as np
import torch

from layout import layout, H, D
from prepare import TABLE, DOWN


def read(path, offsets, layer, part, width, n):
    with open(path,"rb") as f:
        f.seek(offsets[layer,part][0])
        return np.fromfile(f,"u1",n*width).reshape(n,width)


def original(raw):
    if raw.shape[1] == 136:
        lut = np.array([0,.5,1,1.5,2,3,4,6,0,-.5,-1,-1.5,-2,-3,-4,-6])
        b = raw.reshape(-1,17)
        codes = np.concatenate((b[:,1:]%16,b[:,1:]//16),axis=1)
        return np.ldexp(lut[codes],b[:,:1].astype(int)-127).reshape(-1,256)
    if raw.shape[1] == 84:
        d = raw[:,80:].copy().view("<f2").astype("d")
        sc = raw[:,:16]
        v = raw[:,16:80].reshape(-1,2,1,32)
        q = ((v >> np.arange(0,8,2,dtype="u1")[:,None]) & 3).reshape(-1,16,16)
        return (q*(d[:,:1]*(sc%16))[:,:,None]-(d[:,1:]*(sc//16))[:,:,None]).reshape(-1,256)
    file = Path(__file__).resolve().parents[2] / "ds4_iq2_tables_cuda.inc"
    grid = np.array([int(v,16) for v in re.findall("0x[0-9a-f]{16}",file.read_text())[:256]],
                    "<u8").view("u1").reshape(256,8)
    d = raw[:,:2].copy().view("<f2").astype("d")
    cells = raw[:,2:].reshape(-1,8,8)
    s = cells[:,:,4:].copy().view("<u4")
    sign = ((s >> np.arange(0,28,7)) & 127).astype("u1")
    low = np.unpackbits(sign[...,None],axis=-1,bitorder="little")
    low[...,7] = low.sum(axis=-1)%2
    v = grid[cells[:,:,:4]] * (1.-2.*low)
    scales = ((s[...,0]>>28)+.5)*.25*d
    return (v*scales[:,:,None,None]).reshape(-1,256)


def decode(raw,down):
    # Interpret every 16-symbol word as an integer bit stream.
    x = raw[:,:80] if down else raw[:,2:]
    words = x.reshape(-1,5 if down else 4).astype("u8")
    code = (words << np.arange(0,8*words.shape[1],8,dtype="u8")).sum(axis=1)
    table = np.array(DOWN if down else TABLE)
    prefix = 0
    symbols = []
    for k in range(16):
        bits = 3 if down and k%2 else 2
        value = (code % (1<<bits)).astype(int)
        if not k:
            address = value
        elif down:
            address = (4+prefix*8 if k%2 else 36+prefix*4) + value
        else:
            address = (1+prefix)*4 + value
        symbols.append(table[address])
        prefix = value if down else (4*prefix+value)%16
        code >>= bits
    return np.array(symbols).T.reshape(-1,256)


def optimum(x,w,down):
    # Minimize backwards, in float64, independently of the Metal path search.
    lut = np.array(DOWN if down else TABLE)
    width = 128 if down else 256
    mag = np.sqrt(np.mean(x.reshape(-1,width)**2,axis=1) + 1e-20)
    mag = np.repeat(mag,width//16)[:,None,None]
    x,w = x.reshape(-1,16,1,1),w.reshape(-1,16,1,1)
    tail = 0
    for k in reversed(range(16)):
        if not k:
            levels = lut[:4].reshape(1,1,4)
        elif down:
            levels = lut[4:36].reshape(1,4,8) if k%2 else lut[36:].reshape(1,8,4)
        else:
            levels = lut[4:].reshape(1,16,4)
            end = (np.arange(16)[:,None]*4+np.arange(4)[None,:])%16
            tail = tail if k==15 else tail[:,end]
        loss = w[:,k]*(x[:,k]-levels*mag)**2
        if down or not k:
            tail = tail if k==15 else tail[:,None,:]
        tail = (loss+tail).min(axis=2)
        if not down and k==1:
            tail = tail[:,:4]
    return tail.ravel(), mag.ravel()


def check(mx,q2,table):
    lib = torch.mps.compile_shader((table/"encode.metal").read_text())
    a,b = layout(mx,True)[1],layout(q2,False)[1]
    for layer in (0,9,21,32,39):
        for part in range(3 if (table/"offsets").stat().st_size==960 else 2):
            down = part==2
            n = 128
            raw = read(q2,b,layer,part,84 if down else 66,n)
            native = read(mx,a,layer,part,136,n)
            imp = np.fromfile(table/f"{layer:02d}.{'down' if down else 'imp'}",
                              "<f2" if down else "<f4",count=H if down else D).astype("f")
            dst = torch.from_numpy(raw.copy()).to("mps")
            kernel = lib.lab_down if down else lib.lab_encode
            kernel(dst,torch.from_numpy(native).to("mps"),torch.from_numpy(imp).to("mps"),
                   1.,threads=n*16,group_size=128)
            encoded = dst.cpu().numpy()
            mag = -(encoded[:,80:] if down else encoded[:,:2]).copy().view("<f2").astype("d")
            use = mag[:,0]>0
            assert np.all(encoded[~use]==raw[~use]) and use.any()
            x = original(native[use])
            w = np.resize(imp,n*256).reshape(n,256)[use]
            y = decode(encoded[use],down)
            opt,rms = optimum(x,w,down)
            cost = (((x.reshape(-1,16)-rms[:,None]*y.reshape(-1,16))**2) *
                    w.reshape(-1,16)).sum(1)
            np.testing.assert_allclose(cost,opt,rtol=3e-4,atol=1e-10)
            pred = y*np.repeat(mag[use],128 if down else 256,axis=1)
            before = ((original(raw[use])-x)**2*w).sum(1)
            after = ((pred-x)**2*w).sum(1)
            if down or "#define LAB_MIXED" in (table/"encode.metal").read_text():
                assert (after <= 1.005*before+1e-12).all()
            print(layer,part,int(use.sum()),round(after.sum()/before.sum(),5))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mx")
    p.add_argument("q2")
    p.add_argument("table",type=Path)
    check(**vars(p.parse_args()))
