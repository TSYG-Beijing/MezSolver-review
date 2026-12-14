"""R11 whole-vehicle spatial features for stage 2. All learned tensors come from R11."""
import hashlib,json,os,time
from pathlib import Path
import torch
import numpy as np
from displacement.data import PartitionedDisplacementDataset
from displacement.part_decoder import spatial_model,bind_checkpoint
from displacement.objective import tensor_batch
from displacement.scan_backend import configure_scan_backend
from physicsnemo.experimental.models.partitioned_mesh import TemporalPredictor

work=Path(os.environ['WORK11'])
arrays=work/'arrays'
manifest=Path(os.environ['VEHICLE_PARTITION'])/'manifest.json'
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def config():
    return dict(latent_dim=256,part_count=1018,patch_feature_dim=70,hidden_dim=192,spatial_layers=2,
        temporal_layers=4,state_dim=32,scan_backend='mamba',region_attention_heads=4,
        region_attention_width=64,dynamic_region_exchange=True,kinematic_residual=True)
def new_dynamics(dev):
    d=TemporalPredictor(**config()).to(dev)
    configure_scan_backend(d)
    return d
def load_base(p,dev):
    ck=torch.load(p,map_location='cpu',weights_only=True,mmap=True)
    assert ck['stage']==1 and ck['parent_checkpoint'] is None and ck['test_set_used'] is False
    assert ck['specialist_spec']['initialization']=='R11_scratch' and ck['specialist_spec']['warm_start_sha256'] is None
    assert ck['config']['resume'] is None and ck['config']['seed']==20261214
    model=spatial_model(ck).to(dev).eval().requires_grad_(False)
    return ck, model

def dataset(split,ck):
    assert split in ['train','val']
    ds=PartitionedDisplacementDataset(manifest,split,verify_hashes=False,track_reads=True,
        halo_hops=3,region_layers=1,max_graph_nodes=1600000,max_graph_edges=16000000)
    bind_checkpoint(ck,ds)
    return ds

def get_arrays(c):
    item=read(arrays/(c+'.ok'))
    assert item['case']==c and item['split'] in ['train','val']
    return tuple(np.load(arrays/(c+'_'+k+'.npy'),mmap_mode='c') for k in ('u','m'))

def patchfeatures(ds,c):
    assert c in ds.case_ids
    speed=(ds.speeds[ds.case_index[c]]-ds.stats['speed_mean'])/ds.stats['speed_std']
    return np.column_stack([ds.mesh['patch_features'],np.full(ds.patch_count,speed),ds.core_sdf]).astype('f4')

def edges(ptr,neighbor):
    source=np.repeat(np.arange(len(ptr)-1),np.diff(ptr))
    return np.array([source,neighbor],dtype=np.int64)

def region(ds,dev):
    m=ds.mesh
    re=edges(m['region_ptr'],m['region_neighbors'])
    return tensor_batch(dict(region_edge_index=re,region_in_degree=np.bincount(re[1],minlength=ds.patch_count).astype('f4'),
        patch_part_index=m['core_owner_region'].astype(np.int64)+1,large_patch=ds.large_patch),dev)

def static_nodes(ds,dev,indices=None):
    """Assemble geometry and the two membership EmbeddingBag inputs in physical order."""
    from displacement.graph import csr_take
    m=ds.mesh
    if indices is None:indices=np.arange(ds.node_count,dtype=np.int64)
    out=dict(node_static=np.concatenate([m['static'][indices],ds.node_sdf[indices]],-1),
        pool_coordinate=m['pool_coordinate'][indices])
    for name in ['property','topology']:
        ptr,index=csr_take(m[name+'_ptr'],m[name+'_indices'],indices)
        lengths=np.diff(ptr)
        newptr=np.r_[0,np.cumsum(np.maximum(1,lengths))].astype(np.int64)
        newindex=np.zeros(newptr[-1],np.int64)
        newindex[np.arange(len(index))+np.repeat(newptr[:-1]-ptr[:-1],lengths)]=index
        out[name+'_ptr']=newptr
        out[name+'_indices']=newindex
    return tensor_batch(out,dev)

def global_graph(ds,dev):
    """One copy of each reference node. The three-hop encoder is shared by core and halo."""
    m=ds.mesh
    out=static_nodes(ds,dev)
    out.update(region(ds,dev))
    edge=edges(m['edge_ptr'],m['neighbors'])
    a,b=edge
    delta=(m['xyz'][a]-m['xyz'][b])/float(m['scale'])
    flags=m['edge_flags']
    attr=np.column_stack((delta,np.linalg.norm(delta,axis=1),*((flags&(1<<i))!=0 for i in range(3)))).astype('f4')
    cores=m['core_indices'].astype(np.int64)
    assert np.array_equal(np.sort(cores),np.arange(ds.node_count))
    out.update(tensor_batch(dict(edge_index=edge,edge_attr=attr,node_in_degree=np.bincount(b,minlength=ds.node_count).astype('f4'),
        core_index=cores,node_patch=m['node_patch'].astype(np.int64),core_patch=m['node_patch'][cores].astype(np.int64),
        core_slot=ds.detail_slot[cores],core_mask=np.ones(ds.node_count,bool)),dev))
    return out

def verify_local(ds,c,t,global_z,ae,dev):
    """Compare full graph encoding with the unmodified halo implementation."""
    selected=np.unique(np.r_[np.arange(0,ds.patch_count,173),np.flatnonzero(ds.large_patch)[::15]])
    local=ds.graph_batch(c,selected)
    batch=tensor_batch(ds.attach(c,t,local),dev)
    np.testing.assert_allclose(local['patch_features'],patchfeatures(ds,c)[local['global_core_ids']],atol=2e-6,rtol=1e-6)
    actual=ae.encode(batch)[batch['selected']].float()
    expected=global_z[torch.as_tensor(selected,device=dev)]
    diff=(actual-expected).abs()
    print('spatial equivalence',c,t,len(selected),'mean/max',diff.mean().item(),diff.max().item(),flush=True)
    assert diff.square().mean().sqrt()<2.e-4 and diff.max()<.01

@torch.inference_mode()
def encode_cases(ck,ae,dev,rank,world,parent,out,smoke):
    start=time.monotonic()
    out.mkdir(exist_ok=True,parents=True)
    graph=None
    for split in ('train','val'):
        with dataset(split,ck) as ds:
            if graph is None:graph=global_graph(ds,dev)
            mean=torch.tensor(ds.mean,device=dev);std=torch.tensor(ds.std,device=dev)
            todo=ds.case_ids[rank::world]
            if smoke:todo=todo[:1]
            for j,c in enumerate(todo):
                path=out/(c+'.pt')
                if path.exists() and not smoke:
                    prior=torch.load(path,map_location='cpu',mmap=True,weights_only=True)
                    assert prior['sha']==parent and prior['case']==c and prior['split']==split
                    continue
                assert c in ds.case_ids
                y,m=get_arrays(c)
                graph['patch_features']=torch.as_tensor(patchfeatures(ds,c),device=dev)
                count=31 if split=='train' else 1
                z=torch.empty(count,ds.patch_count,256,device=dev)
                valid=torch.empty(count,ds.patch_count,device=dev,dtype=torch.bool)
                for t in range(count):
                    assert split=='train' or t==0
                    mask=torch.as_tensor(m[t],device=dev)
                    graph['observed']=mask[:,None].expand(-1,3).float()
                    graph['q']=torch.where(mask[:,None],(torch.as_tensor(y[t],device=dev)-mean)/std,0.)
                    z[t]=ae.encode(graph).float()
                    valid[t]=torch.zeros(ds.patch_count,device=dev).index_add_(0,graph['node_patch'],mask.float())>0
                    if rank==0 and j==0 and t in (0,1): verify_local(ds,c,t,z[t],ae,dev)
                assert torch.isfinite(z).all()
                payload=dict(case=c,sha=parent,split=split,z=z.cpu(),valid=valid.cpu(),features=graph['patch_features'].cpu())
                torch.save(payload,path.with_suffix('.tmp'))
                path.with_suffix('.tmp').replace(path)
                print('encoded',rank,split,c,count,round(time.monotonic()-start,2),round(torch.cuda.max_memory_allocated(dev)/2**30,2),flush=True)
if __name__=='__main__':
    import sys
    rank=int(os.getenv('LOCAL_RANK',0));world=int(os.getenv('LOCAL_WORLD_SIZE',1))
    dev=torch.device('cuda',rank)
    torch.cuda.set_device(dev);torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    smoke='--smoke' in sys.argv
    p=work/('trial' if smoke else 'spatial')/'best.pt'
    ck,ae=load_base(p,dev)
    encode_cases(ck,ae,dev,rank,world,sha(p),work/('trial/z' if smoke else 'z'),smoke)
