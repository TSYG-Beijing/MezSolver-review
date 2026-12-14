"""R12. Learn a bounded residual on the frozen R11 ensemble, at global FE nodes.
No labels, validity masks, case IDs or future simulation outputs enter forward.
"""
import torch
from torch import nn
from pathlib import Path
import numpy as np
import hashlib,json
ROOT=Path(__file__).resolve().parent
N=1488757

def topology(device,supervision=True,*,directory=None):
    """Read only the reference mesh; joint training never loads R12 weights."""
    folder=ROOT.parent/'geometry'/'topology' if directory is None else Path(directory)
    path=folder/'graph.npz'
    meta=json.loads(path.with_suffix('.json').read_text())
    with path.open('rb') as f:assert hashlib.sha256(f.read()).hexdigest()==meta['sha']
    keys=['x','cols','weight','static','wall']
    if supervision:keys+=['edges','internal','eg','quad','fg','shared','sg','group']
    with np.load(path,allow_pickle=False) as z:
        g={k:torch.from_numpy(z[k]).to(device) for k in keys}
    assert len(g['x'])==N and meta['shared_head_surface']==3874
    g['live']=(g['weight'].sum(1)>0)&~g['wall']
    g['sha']=meta['sha']
    return g

def gather(x,idx):
    return x.index_select(0,idx.reshape(-1)).view(*idx.shape,*x.shape[1:])

def context(mesh,u,prev,clock,speed):
    # Four graph convolutions with reference-moment-compensated physical
    # adjacency. Compute all messages as local differences in mm.
    weight=mesh['weight']
    j=mesh['cols']
    x=mesh['x']
    dx=gather(x,j)-x[:,None,:]
    h=torch.linalg.vector_norm(dx,dim=-1).clamp_min(.25)
    du=gather(u,j)-u[:,None,:]
    stretch=(torch.linalg.vector_norm(dx+du,dim=-1)-h)/h
    grad=torch.linalg.vector_norm(du,dim=-1)/h
    stats=torch.stack([(weight*z).sum(1) for z in (stretch,stretch.abs(),grad,grad.square().clamp(max=100))],1)
    stats=torch.asinh(5*stats)
    levels=[]
    a=u
    for it in range(4):
        delta=(du if it==0 else gather(a,j)-a[:,None,:])
        diff=(delta*weight[:,:,None]).sum(1)
        # Robust local step. Long-range errors cannot dominate the update.
        inc=.68*diff*torch.rsqrt(1.+diff.square().sum(1,keepdim=True)/9.)
        levels.append(inc)
        a=a+inc
    inc=torch.stack(levels,1)
    mag=torch.linalg.vector_norm(inc,dim=2)
    dt=(u-prev)/50.
    timing=torch.stack([clock,speed,clock.square(),speed.square(),
                        torch.sin(clock*3.14159265),torch.cos(clock*3.14159265)])
    inp=torch.cat((mesh['static'],(u/700.).clamp(-4,4),dt.clamp(-4,4),timing[None].expand(N,-1),
        inc.flatten(1),mag,stats),1)
    assert inp.shape==(N,48)
    return inp,inc

class R12(nn.Module):
    def __init__(self,width=64):
        super().__init__()
        self.in_layer=nn.Sequential(nn.Linear(48,width),nn.SiLU())
        self.block=nn.Sequential(nn.Linear(width,width),nn.SiLU(),nn.Linear(width,width),nn.SiLU())
        self.out=nn.Linear(width,7)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
    def forward(self,g,u,prev,clock,speed):
        with torch.no_grad():
            inp,inc=context(g,u,prev,clock,speed)
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=u.is_cuda):
            v=self.in_layer(inp)
            logits=self.out(v+self.block(v)).float()
        # Learn a nodewise multiscale blend and a separate vector residual.
        # At initialization this model reproduces the R11 field exactly.
        blend=1.25*torch.tanh(logits[:,:4])
        local=(inc*blend[:,:,None]).sum(1)
        direct=2.*torch.tanh(logits[:,4:]*.35)
        d=local+direct*clock
        d=d*torch.rsqrt(1.+d.square().sum(1,keepdim=True)/36.)
        return u+d*g['live'][:,None]

@torch.inference_mode()
def predict(model,g,raw,speed_kmh):
    """Input is the released unsmoothed R11 trajectory in mm, solver node order."""
    assert raw.shape==(30,N,3) and raw.dtype==torch.float32 and torch.isfinite(raw).all()
    model.eval()
    out=torch.empty_like(raw)
    speed=raw.new_tensor((float(speed_kmh)-50.)/10.)
    for j in range(30):
        prev=raw[j-1] if j else torch.zeros_like(raw[0])
        out[j]=model(g,raw[j],prev,raw.new_tensor((j+1)/30.),speed)
    assert torch.isfinite(out).all()
    return out
