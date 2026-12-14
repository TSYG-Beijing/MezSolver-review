"""R11 Stage 2. Full mesh latents, full time axis, sampled physical decoder supervision."""
import os,sys,time,json,argparse,math,hashlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from backbone11 import work,manifest,arrays,dataset,region,static_nodes,get_arrays,read,sha,load_base,new_dynamics
from displacement.training_runtime import atomic_save,write_json
from displacement.part_decoder import route_graph
from displacement.objective import tensor_batch

def logger(label,**v):
    print(json.dumps(dict(event=label,**v),allow_nan=False),flush=True)

class Forecast(nn.Module):
    def __init__(self,dy):
        super().__init__()
        self.dy=dy
    def forward(self,initial,feat,geom,t,reference):
        return self.dy.forward_known(initial,feat,geom['patch_part_index'],geom['region_edge_index'],t,reference,geom['region_in_degree'])

class Panels:
    """Cache frozen geometry only. Sampled losses always decode original network outputs."""
    @torch.no_grad()
    def __init__(self,ds,model,dev,rank,is_val):
        self.ae=model
        self.dev=dev
        self.scale=torch.as_tensor(ds.std,device=dev)
        self.mean=torch.as_tensor(ds.mean,device=dev)
        body=~ds.mesh['wall'].astype(bool)
        self.rows=[]
        self.offsets={}
        self.val=is_val
        rng=np.random.default_rng(61413 if is_val else 61414+rank)
        groups=ds.node_group
        # A uniform validation panel, shared across cases. Training uses disjoint RNG streams.
        if is_val:
            self.nodes=rng.choice(np.flatnonzero(body),size=9216,replace=False)
            self.rows=[(i,np.flatnonzero(groups[self.nodes]==i)) for i in range(36) if np.any(groups[self.nodes]==i)]
        else:
            blocks=[]
            counts=np.bincount(groups[body],minlength=36)
            self.prob=np.sqrt(counts)
            self.prob=self.prob/self.prob.sum()
            for i in range(36):
                candidates=np.flatnonzero(groups==i)
                assert len(candidates)>0
                self.offsets[i]=len(blocks)
                for j in range(8):
                    u=rng.choice(candidates,256,replace=len(candidates)<256)
                    start=256*len(blocks)
                    self.rows.append((i,np.arange(start,start+256)))
                    blocks.append(u)
            self.nodes=np.concatenate(blocks)
        assert np.all(body[self.nodes])
        self.index_sha=hashlib.sha256(self.nodes.astype('<i8').tobytes()).hexdigest()
        g=static_nodes(ds,dev,self.nodes)
        patch=ds.mesh['node_patch'][self.nodes].astype(np.int64)
        order=np.argsort(groups[self.nodes],kind='stable')
        active,sizes=np.unique(groups[self.nodes],return_counts=True)
        g.update(tensor_batch(dict(decode_index=np.arange(len(self.nodes)),decode_patch=patch,
            patch_part_index=ds.mesh['core_owner_region'].astype(np.int64)+1,
            part_order=order,part_reverse=np.argsort(order),part_segments=tuple(zip(active.tolist(),sizes.tolist()))),dev))
        self.spatial=model.prepare_decoder(g)
        assert torch.isfinite(self.spatial).all()
        self.panels=[]
        code=patch*4+ds.detail_slot[self.nodes]
        for i,pick in self.rows:
            ids,inv=np.unique(code[pick],return_inverse=True)
            ids=torch.as_tensor(ids,device=dev,dtype=torch.long)
            pick=torch.as_tensor(pick,device=dev,dtype=torch.long)
            sub={'decode_patch':torch.as_tensor(inv.ravel(),device=dev,dtype=torch.long),
                 'decode_index':pick,'pool_coordinate':g['pool_coordinate']}
            # Context depends on spatial features and query coordinates, never the velocity.
            expert=model.specialists[i]
            expert.decode_chunk_size=32768
            ctx=expert.prepare_decoder_context(sub,spatial=self.spatial[pick])
            self.panels.append((i,pick,ids,sub,ctx))
    @torch.no_grad()
    def targets(self,cases):
        self.y=torch.empty(len(cases),30,len(self.nodes),3,dtype=torch.float32,device=self.dev)
        self.mask=torch.empty(self.y.shape[:-1],dtype=torch.bool,device=self.dev)
        for j,c in enumerate(cases):
            u,m=get_arrays(c)
            self.y[j].copy_(torch.from_numpy(u[1:,self.nodes]))
            self.mask[j].copy_(torch.from_numpy(m[1:,self.nodes]))
        assert torch.isfinite(self.y).all()
    def sample(self,rng,n):
        return [self.offsets[k]+int(rng.integers(8)) for k in rng.choice(36,n,replace=False,p=self.prob)]
    def decode(self,z,feat,geom,panels):
        out=[];cols=[]
        for j in panels:
            i,pick,ids,sub,ctx=self.panels[j]
            routed=self.ae.detail.routed_latents(z,dict(detail_ids=ids,large_patch=geom['large_patch']))
            batch=dict(sub,patch_features=feat[ids//4])
            pred=self.ae.specialists[i]._decode_frame_chunk(batch,routed,ctx)
            out.append(pred.float())
            cols.append(pick)
        return torch.cat(out,1),torch.cat(cols)
    def loss(self,z,feat,geom,case,panels):
        pred,ids=self.decode(z,feat,geom,panels)
        true=self.y[case][:,ids]
        m=self.mask[case][:,ids]
        error=pred-(true-self.mean)/self.scale
        # Combine common physical units and component-balanced normalized fields.
        sq=.75*(error*self.scale/85.).square().sum(-1)+.25*error.square().sum(-1)
        velocity=(error[1:]-error[:-1])*self.scale/50.
        return (sq*m).mean()+.15*(velocity.square().sum(-1)*(m[:-1]&m[1:])).mean()

@torch.no_grad()
def load_latents(cases,folder,parent,dev,is_val=False):
    n=len(cases);count=1 if is_val else 31
    z0=torch.empty(n,5055,256,device=dev)
    targets=None if is_val else torch.empty(n,30,5055,256,dtype=torch.float16,device=dev)
    feat=torch.empty(n,5055,70,device=dev)
    masks=None if is_val else torch.empty(n,30,5055,dtype=torch.bool,device=dev)
    for j,c in enumerate(cases):
        d=torch.load(folder/(c+'.pt'),map_location='cpu',mmap=True,weights_only=True)
        assert d['case']==c and d['sha']==parent and d['split']==('val' if is_val else 'train')
        assert d['z'].shape==(count,5055,256)
        z0[j].copy_(d['z'][0]);feat[j].copy_(d['features'])
        if not is_val:
            targets[j].copy_(d['z'][1:])
            masks[j].copy_(d['valid'][1:])
    return z0,feat,targets,masks

@torch.no_grad()
def evaluate(net,valset,panel,geom,times,ref,rank,world):
    initial,features,_,_=valset
    net.eval()
    n=len(initial)
    data=torch.zeros(n,30,3,device=initial.device,dtype=torch.float64)
    for ci in range(rank,n,world):
        f=features[ci]
        z=net(initial[ci],f,geom,times,ref)[1:].float()
        pred,ids=panel.decode(z,f,geom,range(len(panel.panels)))
        pred=pred*panel.scale+panel.mean
        truth=panel.y[ci][:,ids]
        mask=panel.mask[ci][:,ids]
        data[ci,:,0]=((pred-truth).double().square().sum(-1)*mask).sum(1)
        data[ci,:,1]=(truth.double().square().sum(-1)*mask).sum(1)
        data[ci,:,2]=mask.sum(1)
    if world>1:dist.all_reduce(data)
    e,u,w=data.unbind(-1)
    assert torch.isfinite(data).all() and (w>0).all() and (u>0).all()
    net.train()
    return dict(panel_rmse_mm=float((e.sum()/w.sum()).sqrt()),panel_relative_pct=float((e/u).sqrt().mean()*100),
        panel_last_mm=float((e[:,-1].sum()/w[:,-1].sum()).sqrt()),node_frames=int(w.sum()))

def run(a,dev,rank,world):
    begin=time.monotonic()
    torch.manual_seed(a.seed)
    torch.cuda.manual_seed_all(a.seed)
    rng=np.random.default_rng(a.seed+rank+4000)
    sampler=np.random.default_rng(a.seed+100)
    root=work/'trial' if a.smoke else work
    out=root/'trajectory'
    out.mkdir(exist_ok=True,parents=True)
    p=(root if a.smoke else work/'spatial')/'best.pt'
    parent=sha(p)
    ck,ae=load_base(p,dev)
    with dataset('train',ck) as ds, dataset('val',ck) as dv:
        tc=ds.case_ids[:1] if a.smoke else list(ds.case_ids)
        vc=dv.case_ids[:1] if a.smoke else list(dv.case_ids)
        assert not set(tc)&set(vc)
        geom=region(ds,dev)
        ref=ds.trajectory_time_scale(tc[0])
        ids=[ds.case_index[c] for c in tc+vc]
        grid=ds.times[ids[0]]
        assert all(np.array_equal(ds.times[i],grid) for i in ids)
        times=torch.as_tensor(grid,device=dev,dtype=torch.float64)
        trainp=Panels(ds,ae,dev,rank,False)
        valp=Panels(dv,ae,dev,rank,True)
        trainp.targets(tc);valp.targets(vc)
        initial,features,targets,valid=load_latents(tc,root/'z',parent,dev)
        valset=load_latents(vc,root/'z',parent,dev,True)
        counts=torch.as_tensor(np.diff(ds.mesh['core_ptr']),device=dev,dtype=torch.float32)
        weights=counts.clamp_min(1.).sqrt()
        weights=weights/weights.mean()
        large=geom['large_patch']
        clock=ds.temporal_reference_time
        coef=(.7+torch.arange(1,31,device=dev)/50.).view(30,1)
        sw=weights[None,:]*coef
    dy=new_dynamics(dev)
    net=Forecast(dy)
    fingerprint=hashlib.sha256()
    for k,v in dy.state_dict().items():
        fingerprint.update(k.encode());fingerprint.update(v.detach().cpu().contiguous().numpy().tobytes())
    if world>1:train_net=DDP(net,device_ids=[rank],gradient_as_bucket_view=True)
    else:train_net=net
    opt=torch.optim.AdamW(dy.parameters(),lr=a.lr,weight_decay=1.e-5,fused=True)
    opts=dict(**vars(a),world=world,stage=2,train_cases=tc,validation_ids=vc,validation_sha=valp.index_sha,
        architecture=dy.model_kwargs,initialization='random',start_sha=fingerprint.hexdigest(),parent_sha=parent,
        panel_nodes=len(valp.nodes),trajectory_training='all 30 frames and all valid regional latents, sampled physical decoder')
    if rank==0:
        write_json(out/'config.json',opts)
        logger('initialized',seconds=round(time.monotonic()-begin,2),cases=len(tc),seed=a.seed,digest=fingerprint.hexdigest())
    # Standardize the coarse and active detail channels with training labels only.
    s=torch.zeros(256,device=dev,dtype=torch.float64);s2=torch.zeros_like(s);cnt=torch.zeros_like(s)
    for j in range(len(tc)):
        v=targets[j].float()
        sel=valid[j]
        for sl,mask in ((slice(None,128),sel),(slice(128,None),sel&large)):
            w=mask.unsqueeze(-1)
            sample=v[:,:,sl]
            s[sl]+=(sample*w).sum((0,1))
            s2[sl]+=(sample.square()*w).sum((0,1))
            cnt[sl]+=mask.sum()
    var=(s2/cnt-(s/cnt).square()).clamp_min(.02).float()
    inv=var.reciprocal()
    assert torch.isfinite(inv).all()
    if rank==0:atomic_save(out/'train_stats.pt',dict(mean=(s/cnt).float(),var=var,train_cases=tc,sha=parent))
    records=[];track=[];best=float('inf')
    start=time.monotonic()
    for step in range(1,a.steps+1):
        lr=a.lr*min(1.,(step+4)/min(a.warmup,max(a.steps//8,1)))*(.04+.96*(1+math.cos(math.pi*step/a.steps))/2)
        for g in opt.param_groups:g['lr']=lr
        ci=int(sampler.choice(len(tc),world,replace=len(tc)<world)[rank])
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=a.bf16):
            f=features[ci]
            z=train_net(initial[ci],f,geom,times,ref)[1:].float()
            dz=z-targets[ci].float()
            sq=dz.square()*inv
            m=valid[ci]*sw
            coarse=(sq[:,:,:128].mean(-1)*m).mean()
            detail=(sq[:,:,128:].mean(-1)*m*large).sum()/(m*large).sum().clamp_min(1)
            latent=coarse+.08*detail
            field=trainp.loss(z,f,geom,ci,trainp.sample(rng,a.groups))
            loss=field+(.1+.4*max(0.,1-step/max(1,a.steps*.25)))*latent
        loss.backward()
        torch.nn.utils.clip_grad_norm_(dy.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        track.append(torch.stack([loss.detach(),field.detach(),latent.detach()]))
        do_eval=step==a.steps or step%a.evaluate==0 or step==min(100,a.steps)
        if step%a.log==0 or step==1 or do_eval:
            metrics=torch.stack(track).mean(0)
            if world>1:dist.all_reduce(metrics);metrics/=world
            track.clear()
            row=dict(step=step,loss=float(metrics[0]),field=float(metrics[1]),latent=float(metrics[2]),lr=lr,
                peak_GiB=round(torch.cuda.max_memory_allocated(dev)/2**30,2),sec=round(time.monotonic()-begin,3),
                ms_step=round(1000*(time.monotonic()-start)/step,3))
            if do_eval:
                row.update(evaluate(net,valset,valp,geom,times,ref,rank,world))
                score=row['panel_rmse_mm']+.6*row['panel_relative_pct']
                if score<best:
                    best=score
                    if rank==0:
                        obj={key:ck[key] for key in ('format','ae_kwargs','ae_state','specialist_spec','manifest_signature')}
                        obj.update(stage=2,epoch=step,step=step,epoch_unit='optimizer_update',test_set_used=False,
                            temporal_reference_time=clock,parent_checkpoint=dict(stage=1,epoch=ck['epoch'],sha256=parent),
                            dynamics_kwargs=dy.model_kwargs,dynamics_state=dy.state_dict(),config=opts,validation=row,
                            best_score=best,best_epoch=step,one_step_kwargs=None,one_step_state=None)
                        atomic_save(out/'best.pt',obj)
            if rank==0:
                records.append(row)
                with (out/'history.jsonl').open('a') as fp:fp.write(json.dumps(row,allow_nan=False)+'\n')
                logger('update',**row)
                if do_eval:
                    atomic_save(out/'last_optimizer.pt',dict(step=step,optimizer=opt.state_dict(),dynamics=dy.state_dict(),
                        config=opts,parent=parent,stage=2))
    if rank==0:
        summary=dict(success=True,step=a.steps,score=best,seconds=round(time.monotonic()-begin,2),sha=sha(out/'best.pt'))
        write_json(out/'complete.json',summary);logger('done',**summary)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,default=20261215)
    p.add_argument('--steps',type=int,default=12000)
    p.add_argument('--warmup',type=int,default=240)
    p.add_argument('--lr',type=float,default=.00055)
    p.add_argument('--groups',type=int,default=4)
    p.add_argument('--log',type=int,default=100)
    p.add_argument('--evaluate',type=int,default=500)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--bf16',action=argparse.BooleanOptionalAction,default=True)
    args=p.parse_args()
    rank=int(os.getenv('LOCAL_RANK',0));world=int(os.getenv('LOCAL_WORLD_SIZE',1))
    dev=torch.device('cuda',rank);torch.cuda.set_device(dev);torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    if world>1:dist.init_process_group(backend='nccl',device_id=dev)
    try:run(args,dev,rank,world)
    finally:
        if world>1:dist.destroy_process_group()
