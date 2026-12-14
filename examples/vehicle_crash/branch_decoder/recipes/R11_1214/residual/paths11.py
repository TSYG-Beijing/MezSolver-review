"""Common paths and integrity checks for the from-scratch R11 run."""
import hashlib
import json
import os
from pathlib import Path

if not __debug__:
    raise RuntimeError("Run without -O so all provenance and validation checks are active")
here = Path(__file__).resolve().parent
project = here.parent
work = Path(os.environ['WORK11']).resolve()
assets = Path(os.environ['VEHICLE_PARTITION']).resolve()
tmp = work / 'residual'
runs = tmp / 'runs'
release = work / 'release'
trajectory = work / 'trajectory' / 'best.pt'
spatial = work / 'spatial' / 'best.pt'
branches = ['fullA', 'fullB', 'fullC']


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def save_json(path, record):
    file = Path(path)
    file.parent.mkdir(parents=True, exist_ok=True)
    tmp_file = file.with_suffix(file.suffix + f'.pending-{os.getpid()}')
    tmp_file.write_text(json.dumps(record, allow_nan=False, ensure_ascii=False, indent=2) + '\n')
    tmp_file.replace(file)


def read_json(path):
    return json.loads(Path(path).read_text())


def group_names(stage):
    assert stage in (2, 3)
    return [b + f'qs{stage}' for b in branches]


def model_label(stage):
    return '_'.join(group_names(stage))


def check_backbone(ck, stage):
    assert ck['stage'] == stage and ck['epoch'] > 0
    assert ck['test_set_used'] is False and not ck.get('correction_state')
    spec = ck['specialist_spec']
    assert spec['initialization'] == 'R11_scratch'
    assert spec.get('warm_start_sha256') is None and spec.get('warm_start_epoch') is None
    assert spec['group_sha256'] == digest(project/'part_groups.json')
    if stage == 1:
        assert ck['parent_checkpoint'] is None
    else:
        assert ck['parent_checkpoint']['stage'] == 1
        assert ck['dynamics_state'] and ck['ae_state']
