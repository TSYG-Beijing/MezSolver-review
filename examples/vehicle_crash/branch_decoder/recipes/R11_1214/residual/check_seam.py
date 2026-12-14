"""CPU check of paired-edge sampling, physical scaling and backpropagation."""
from pathlib import Path
import tempfile
import numpy as np
import torch
from seam11 import PairTable,tune_weight
from neural11 import create,trajectory
torch.set_num_threads(2)
torch.manual_seed(15)
with tempfile.TemporaryDirectory() as td:
    p=Path(td)/'routes';p.mkdir()
    np.savez(p/'fake_pair_0.npz',indices=np.arange(3),edges=np.array([[0,0,2,7],[1,2,8,14],[2,0,5,0]]),length=np.array([3.,6.,12.]),counts=[1,1,1])
    pairs=PairTable(td,'fake',0,'cpu')
    speed=torch.tensor([.6,.7])
    pi,ci,v,edge=pairs.sample(80,speed,.02,torch.Generator().manual_seed(2))
    assert torch.equal(ci[80:90],ci[90:]) and torch.equal(v[80:90],v[90:])
    a,d=create({'latent':24,'width':48,'freq':0},3,16,'cpu')
    obs=torch.randn(2,3,30,6)
    y=torch.randn(2,3,30,16,3)
    mask=torch.rand(2,3,30,16)>.1
    scale=torch.tensor([5.,8.,7.])
    y_norm=y[ci,pi]/scale[pi,None,None,None]
    pred,_=trajectory(a,d,v,obs[ci,pi],pi)
    point=((pred-y_norm).square().sum(-1)*mask[ci,pi]).mean()
    loss=pairs.penalty(pred,y_norm,mask[ci,pi],scale[pi],80,edge)
    z=pred*scale[pi,None,None,None]-y[ci,pi]
    q=[]
    for i in range(len(pi[80:])//2):
        l,r,h=[v[i] for v in edge]
        j,k=80+i,90+i
        good=mask[ci[j],pi[j],:,l]&mask[ci[k],pi[k],:,r]
        q.append(((z[j,:,l]-z[k,:,r])[good]/(.13*h)).square().sum(-1))
    u=torch.cat(q)
    torch.testing.assert_close(loss,(2*u/((1+u).sqrt()+1)).mean())
    coef=tune_weight(point,loss,d.readout[-1].weight,None)
    (point+coef*loss).backward()
    assert d.state.grad.abs().sum()>0
    stats=pairs.metric(a,d,(obs,y,mask,None),speed,scale,trajectory)
    assert min(stats.values())>0
    print('paired seam gradient and validation passed',stats,coef.item())
