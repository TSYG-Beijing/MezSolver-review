"""Publish the predeclared Stage 2 residual ensemble and the complete fresh R11 backbone."""
import json
from pathlib import Path
import shutil
import tempfile
import torch
from paths11 import (digest, group_names, here, model_label, project, read_json,
                     release, runs, save_json, tmp, trajectory, work)


def source_files():
    scripts = ('cache11.py', 'engine11.py', 'neural11.py', 'paths11.py',
               'metrics11.py', 'extra_metrics11.py', 'replay11.py')
    files = [here / name for name in scripts]
    files += [project/'part_groups.json']
    files += sorted((project/'training'/'displacement').glob('*.py'))
    return {str(path.relative_to(project)):digest(path) for path in files}


def main():
    meta = read_json(runs/'provenance.json')
    names = group_names(2)
    weights = {name:digest(tmp/(name+'.pt')) for name in names}
    candidate = read_json(runs/'eval'/model_label(2)/'provenance.json')
    assert weights == candidate['weights']
    assert candidate['inputs'] == [0] and candidate['parent_sha'] == meta['parent_sha']
    for stage in (2,3):
        row = read_json(runs/'eval'/model_label(stage)/'summary.json')
        assert row['model']==model_label(stage) and set(row['cases'])==set(meta['cases']['val'])
    for name in names:
        ck = torch.load(tmp/(name+'.pt'),mmap=True,map_location='cpu',weights_only=True)
        assert ck['parent_sha']==meta['parent_sha'] and ck['train_cases']==meta['cases']['train']
        assert ck['stage']==2 and ck['encoding']=='symmetric_int8_per_state'
        del ck
    slot_path = tmp/'reference_slots.npz'
    files = {'backbone.pt':(trajectory,meta['parent_sha']),
             'reference_slots.npz':(slot_path,digest(slot_path))}
    files.update({name+'.pt':(tmp/(name+'.pt'),sha) for name,sha in weights.items()})
    record = dict(
        model=model_label(2), initialization='R11_scratch', weights=weights,
        parent_sha=meta['parent_sha'], parent_epoch=meta['parent_epoch'],
        parent_epoch_unit=meta['parent_epoch_unit'],
        spatial_sha=meta['spatial_sha'], spatial_epoch=meta['spatial_epoch'],
        signature=meta['signature'], mesh_sha=meta['mesh_sha'], slots_sha=files['reference_slots.npz'][1],
        source=source_files(), test_used=False, split='val', cases=meta['cases']['val'],
        frames=list(range(1,31)), input_frames=[0], merge='fixed equal mean of A/B/C',
        weight_bytes=sum((tmp/(n+'.pt')).stat().st_size for n in names),
        backbone_bytes=trajectory.stat().st_size)
    if release.exists():
        assert read_json(release/'model.json') == record, 'Different release already exists'
    else:
        # All files are staged together on WORK11. Only atomically publish a verified directory.
        with tempfile.TemporaryDirectory(dir=work,prefix='stage_release_') as staging:
            dest = Path(staging)/'release'
            dest.mkdir()
            for name,(src,sha) in files.items():
                shutil.copyfile(src,dest/name)
                assert digest(dest/name)==sha
            save_json(dest/'model.json',record)
            dest.rename(release)
    for name,(_,sha) in files.items():
        assert digest(release/name)==sha
    print('locked',release,digest(release/'model.json'),flush=True)


if __name__=='__main__':
    main()
