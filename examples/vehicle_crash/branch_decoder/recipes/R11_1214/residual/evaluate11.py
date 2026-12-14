"""Validation-only comparison of the two prescribed three-branch releases."""
import numpy as np
import torch

from cache11 import score, worker
from data11 import cases, cache, expected, manifest, mesh, read, speeds
from engine11 import Correction
from extra_metrics11 import extra
from paths11 import digest, group_names, model_label, read_json, runs, save_json, tmp


@torch.inference_mode()
def main():
    rank, world, dev = worker()
    assert world == 8
    with mesh() as ge:
        body = ~ge['wall'].astype(bool)
        key = torch.as_tensor(ge['node_patch'], device=dev, dtype=torch.long)
    candidates = {}
    for stage in (2, 3):
        out = runs/'eval'/model_label(stage)
        out.mkdir(exist_ok=True, parents=True)
        modules = []
        for name in group_names(stage):
            net = Correction(tmp/(name+'.pt'), dev, expected, body)
            assert net.name == name and net.train_cases == cases['train']
            modules.append(net)
        if rank == 0:
            save_json(out/'provenance.json', dict(
                model=model_label(stage), parent_sha=expected, inputs=[0],
                weights={n:digest(tmp/(n+'.pt')) for n in group_names(stage)}))
        candidates[stage] = (out, modules)
    for c in cases['val'][rank::world]:
        assert read_json(cache/f'{c}.ok') == dict(case=c, split='val', sha=expected, observations=[0])
        base = torch.from_numpy(read(c,'ref')).to(dev)
        # Produce both predictions before loading any held-out target.
        pred = {stage:sum(net(base,speeds[c]) for net in nets)/len(nets)
                for stage, (_, nets) in candidates.items()}
        y = torch.from_numpy(read(c,'true')).to(dev)
        valid = torch.from_numpy(read(c,'mask')).to(dev)
        times = np.asarray(manifest['times'][manifest['case_ids'].index(c)])[1:]
        for stage, value in pred.items():
            record=extra(value,y,valid)
            record.update(input_frames=np.array([0]),parent_sha=expected)
            stats = score(candidates[stage][0]/f'{c}.npz',model_label(stage),c,times,
                          value,y,valid,key,5055,extra=record)
            print('score',model_label(stage),c,*stats,flush=True)
        del pred, value, y, base, valid


if __name__ == '__main__':
    main()
