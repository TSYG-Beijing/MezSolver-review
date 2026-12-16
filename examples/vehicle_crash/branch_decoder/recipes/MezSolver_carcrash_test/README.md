# MezSolver_carcrash_test

This recipe trains a whole-vehicle displacement model from random initialization.
It fits 92 frontal impacts and selects checkpoints on 12 validation cases. The
remaining 12 cases are reserved for testing. The rollout takes a reference mesh,
a prescribed impact speed and the frame-zero state. It predicts 30 frames of
three-dimensional displacement in millimetres, every 5 ms through 150 ms.

## Start with Python

Run these commands from the repository root in Python 3.11 or newer with
NumPy, PyTorch and OmegaConf. Both checks use synthetic inputs or print a
plan. They need no GPU, vehicle data, weights or network access.

```bash
RECIPE=examples/vehicle_crash/branch_decoder/recipes/MezSolver_carcrash_test
python "$RECIPE/train.py" check
python "$RECIPE/train.py" train --num-gpus 2 --dry-run
python -B -m unittest discover -s "$RECIPE/tests" -v
```

[train.py](train.py) handles inputs and hardware selection.
[Pipeline.run()](pipeline.py) executes routing, spatial and temporal
training, residual branches, joint refinement, geometry correction and a
fresh validation replay. The [model API guide][api] shows the actual model
calls. The `check` command reads all seven YAML files and exercises seam
sampling, joint INT8 decoders and geometry correction.

[api]: ../../../../../docs/api/models/partitioned_mesh.rst

## Prepare a training host

- Follow the [vehicle setup](../../../README.md#prepare-the-example) for
  Linux, CUDA PyTorch, BF16 support, NCCL and the compatible Mamba extension.
  Install the PhysicsNeMo checkout containing the experimental models.
- Supply the [partition](../../../vehicle_partition/README.md) and original
  HDF5 data, including masks and element activity. The [topology files][graph]
  download automatically if missing. The launcher validates the two digests
  and copies them to `geometry/topology/` inside the run directory.
  Keep `manifest.json` in the partition root. Link `training_hdf5` to
  the data directory if needed. A symlink to a different manifest directory
  can redirect relative paths to an inference-only sample.
- The reference used eight 80 GB H100 GPUs. Allow more than 243 GiB of
  scratch space. Fewer GPUs increase the per-worker memory demand. Large
  frame caches use file-backed arrays and host memory when needed. Allow
  extra host RAM for latent tensors and use fast local storage. A single
  GPU does not guarantee that the model and cache will fit.

[graph]: ../../../README.md#static-topology

## Launch a fresh run

Run the launcher once outside `torchrun`. Choose separate, unused absolute
directories for results and scratch storage. This example selects two GPUs.

```bash
export OUTPUT_DIR="$PWD/runs/MezSolver_carcrash_test"
export MEZSOLVER_WORK=/scratch/MezSolver_carcrash_test
python "$RECIPE/train.py" train --num-gpus 2
```

| Option | Environment | Default |
| --- | --- | --- |
| `--num-gpus` | `NUM_GPUS` | All visible CUDA devices |
| `--partition` | `VEHICLE_PARTITION` | `examples/vehicle_crash/vehicle_partition` |
| `--topology-dir` | `TOPOLOGY_DIR` | `examples/vehicle_crash/topology` |
| `--output-dir` | `OUTPUT_DIR` | `branch_decoder/runs/MezSolver_carcrash_test` |
| `--work-dir` | `MEZSOLVER_WORK` or legacy `WORK11` | `/dev/shm/MezSolver_carcrash_test` |
| `--offline` | — | Download missing topology files if needed |

CLI values take precedence. The launcher respects `CUDA_VISIBLE_DEVICES`
and assigns ranks to visible devices in order. For example, to select the
third and fifth physical GPUs on an unrestricted host, run
`CUDA_VISIBLE_DEVICES=2,4 python "$RECIPE/train.py" train --num-gpus 2`.
On managed hosts, keep the scheduler's mask. The optional Bash wrapper
`bash "$RECIPE/train.sh" train --num-gpus 2` forwards to Python.

The three residual branches each retain eight logical shards. The launcher
assigns these shards to the available workers. Joint and geometry training
balance uneven frame counts across ranks and exclude padding from the loss.
The number of updates in the spatial and temporal stages stays fixed.
Changing the worker count changes the global batch size and can change
accuracy and runtime. Use eight workers for the original training layout.

Edit [conf](conf) before a new run. Leave `geometry.objective.world` at
`auto` to follow the launcher. An explicit positive value must match the
worker count. The individual spatial, temporal, joint and geometry entry
points accept `--config`. Explicit stage arguments take precedence over
YAML. The residual trainer takes a positional YAML path. The spatial model
and three residual branches use seed `20261214` for this protocol.

| Stage | Configuration | Default training and selection |
| --- | --- | --- |
| Routing | [Pipeline.routes](pipeline.py) | Build parent16, part16 and oblique16 routes and sample paired physical edges. |
| Spatial | [stage1.yaml](conf/stage1.yaml) | Use the circular assembly supervision preset for 120 epochs of 32 updates. |
| Temporal | [temporal.yaml](conf/temporal.yaml) | Encode the trajectories and train a Mamba predictor for 10,000 updates. |
| Residual | [A](conf/fullA.yaml), [B](conf/fullB.yaml), [C](conf/fullC.yaml) | Share speed perturbations across paired endpoints and compare the two quantized candidates on validation data. |
| Joint | [joint.yaml](conf/joint.yaml) | Freeze temporal states and jointly refine 24 spatial decoders for six epochs. |
| Geometry | [geometry.yaml](conf/geometry.yaml) | Train for 20 epochs with a 6 mm correction bound. Select using validation displacement and geometry metrics. |
| Release | [Pipeline.geometry](pipeline.py) | Recompute all 12 validation trajectories from frame zero and check 390 metrics against the selected candidate. |

The launcher copies the recipe into the run directory, records the YAML
values and SHA-256 hashes in `runtime/recipe.json` and archives the imported
model sources in `runtime/partitioned_mesh/`. Python continues to import the
installed PhysicsNeMo package. A mismatch between the archived and installed
model sources fails verification. Routing runs before backbone training in
this launcher. The residual-only utilities write a separate package under
`$WORK11/release` with `scope=residual`. Use `scope=vehicle` for the final
whole-vehicle model, including any selected geometry correction.

## Resume a run

For an interrupted new-style run, correct the failure and run the saved
copy of the launcher. Keep the original work directory, partition, worker
count and environment. Use only trusted snapshots.

```bash
python "$OUTPUT_DIR/train.py" resume
```

The launcher verifies the saved inputs, skips steps marked successful in
`logs/` and preserves partial spatial, temporal or geometry output in a
sibling `*.interrupted-*` directory before restarting that stage. The
residual and joint trainers retain their own recovery logic. Older runs
must use their original matching launcher and source snapshot.

## Monitor, verify and predict

```bash
tail -f "$OUTPUT_DIR/logs/run.log"
# After training finishes
test "$(cat "$OUTPUT_DIR/logs/finish.status")" = 0
(cd "$OUTPUT_DIR/release" && sha256sum -c SHA256SUMS)
cat "$OUTPUT_DIR/result.json"
```

Keep the entire `release/` directory. Its `model.json` identifies the new
model as `MezSolver_carcrash_test` and records the selected branch ensemble
separately. The release includes the backbone, three decoders, optional
geometry head, node mappings, topology, source, configuration and
`verification.json` with validation results.

Set `VALIDATION_CASE` to an ID from the validation set. Retain the same
`VEHICLE_PARTITION` and PhysicsNeMo environment and load the scripts in the release.
The NPZ output contains displacements, node IDs, time grid and speed.

```bash
B="$OUTPUT_DIR/release"
export VEHICLE_PARTITION="${VEHICLE_PARTITION:-$PWD/examples/vehicle_crash/vehicle_partition}"
export WORK11="${MEZSOLVER_WORK:-$OUTPUT_DIR}"
export PARTS_GROUP_FILE="$B/source/part_groups.json"
export PYTHONPATH="$B/source:$B/source/training:$B/source/residual${PYTHONPATH:+:$PYTHONPATH}"
DEST=$(mktemp -d "$OUTPUT_DIR/predict_XXXXXXXX")
python -B "$B/source/inference1214.py" \
    --release "$B" --out "$DEST" --case "$VALIDATION_CASE" --predict-only
```

This entry point is restricted to the validation split. Historical releases
retain their original manifests and must use their matching frozen source.
Renaming a recipe does not establish numerical equivalence to earlier weights.
