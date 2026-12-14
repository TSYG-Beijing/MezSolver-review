"""Bind the residual training run to one locally trained R11 checkpoint pair."""
import os
import sys
import torch
from pathlib import Path
from paths11 import (assets, branches, check_backbone, digest, here, project, read_json,
                     runs, save_json, spatial, tmp, trajectory)


def checkpoint(path, stage):
    assert not path.is_symlink() and path.is_file(), path
    ck = torch.load(path, map_location='cpu', mmap=True, weights_only=True)
    check_backbone(ck, stage)
    return ck


def audit():
    assert os.environ.get('PARTS_WARM_START') is None
    assert Path(os.environ['PARTS_GROUP_FILE']).resolve() == project/'part_groups.json'
    a = checkpoint(spatial, 1)
    d = checkpoint(trajectory, 2)
    assert a['manifest_signature'] == d['manifest_signature']
    a_sha = digest(spatial)
    assert d['parent_checkpoint']['sha256'] == a_sha
    assert d['parent_checkpoint']['epoch'] == a['epoch']
    assert a['specialist_spec'] == d['specialist_spec']
    assert d.get('config',{}).get('initialization','random') == 'random'
    manifest = read_json(assets/'manifest.json')
    cases = {k: manifest['splits'][k] for k in ('train','val')}
    assert len(set(cases['train'])) == len(cases['train']) == 92
    assert len(set(cases['val'])) == len(cases['val']) == 12
    assert not set(cases['train']) & set(cases['val'])
    assert set(cases['train']) == set(manifest['normalization']['fit_cases'])
    # Lock the training definition, including seeds, when creating the first cache.
    files = [here / name for name in ('cache11.py','partition11.py','data11.py',
                                      'train11.py','neural11.py','seam11.py','routes_seam.py')]
    files += [here / (b+'.json') for b in branches]
    files += sorted((project / 'training' / 'displacement').glob('*.py'))
    files += [project/'geometry/topology/graph.json',project/'launch_backbone.sh',project/'temporal11.py',project/'backbone11.py']
    record = dict(task='R11_1214',initialization='R11_scratch', spatial_sha=a_sha, spatial_epoch=a['epoch'],
                  parent_sha=digest(trajectory), parent_epoch=d['epoch'],
                  parent_epoch_unit=d.get('epoch_unit','epoch'),
                  initial_weights_sha=d.get('config',{}).get('start_sha'),
                  signature=d['manifest_signature'], mesh_sha=manifest['mesh_sha256'],
                  cases=cases, observations=[0], test_used=False,
                  seeds=dict(model=20261214,route=2718,sampling=127),
                  source={str(p.relative_to(project)):digest(p) for p in files})
    target = runs/'provenance.json'
    if target.is_file():
        if record != read_json(target):
            raise RuntimeError('Existing residual directory belongs to another training definition or parent')
    else:
        assert not (tmp/'cache').exists() and not any((tmp/b).exists() for b in branches)
        save_json(target, record)
    print('from-scratch spatial',record['spatial_epoch'],record['spatial_sha'])
    print('from-scratch trajectory',record['parent_epoch'],record['parent_sha'])


def verify_cache():
    info=read_json(runs/'provenance.json')
    cache=tmp/'cache'
    names={c:s for s,cs in info['cases'].items() for c in cs}
    assert {x.stem for x in cache.glob('*.ok')} == set(names)
    assert {x.name for x in cache.glob('*.npy')} == {
        f'{c}_{k}.npy' for c in names for k in ('ref','mask','true')}
    for c,split in names.items():
        assert read_json(cache/f'{c}.ok') == dict(
            sha=info['parent_sha'],case=c,split=split,observations=[0])
    print('checked cached predictions',len(names),'from R11 frame zero')


if __name__=='__main__':
    if sys.argv[1:] == ['--check-cache']:
        verify_cache()
    else:
        assert not sys.argv[1:]
        audit()
