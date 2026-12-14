"""Post-training storage compression only. Run evaluation again on the packaged model."""
import os,sys,torch,hashlib
from pathlib import Path
from engine11 import digest
torch.set_num_threads(4)
from paths11 import tmp as root
for name in sys.argv[1:]:
    p=root/(name+'.pt')
    obj=torch.load(p,map_location='cpu',weights_only=True,mmap=True)
    for sh in obj['shards']:
        v=sh['dy']['state'].float()
        scale=(v.abs().amax(-1,keepdim=True)/127).clamp_min(1e-6).half()
        sh['state_scale']=scale
        sh['dy']['state']=torch.round(v/scale.float()).clamp(-127,127).to(torch.int8)
    obj['source_sha']=digest(p)
    obj['encoding']='symmetric_int8_per_state'
    obj['name']+='q'
    dest=root/(obj['name']+'s'+str(obj['stage'])+'.pt')
    tmp=dest.with_suffix('.tmp')
    torch.save(obj,tmp)
    tmp.replace(dest)
    print(dest,dest.stat().st_size,digest(dest))
