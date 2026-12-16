# MezSolver_carcrash_test

This recipe trains a whole-vehicle displacement model from random initialization.
It fits 92 frontal impacts and selects checkpoints on 12 validation cases. The
remaining 12 cases are reserved for testing. The rollout takes a reference mesh,
a prescribed impact speed and the frame-zero state. It predicts 30 frames of
three-dimensional displacement in millimetres, every 5 ms through 150 ms.

## Start with Python

Run these commands from the repository root in Python 3.11 or newer with
NumPy, PyTorch and OmegaConf. The checkpoint and routing tests also need
h5py and the [installed model package](../../../../../README.md#install-the-models)
from this revision.
The checks use synthetic inputs or print a plan. They need no GPU, vehicle
data, weights or network access.

```bash
RECIPE=examples/vehicle_crash/branch_decoder/recipes/MezSolver_carcrash_test
python "$RECIPE/train.py" check
python "$RECIPE/train.py" train --num-gpus 2 --dry-run
python -B -m unittest discover -s "$RECIPE/tests" -t "$RECIPE" -v
```

[train.py](train.py) handles inputs and hardware selection.
[Pipeline.run()](pipeline.py) executes routing, spatial and temporal
training, residual branches, joint refinement, geometry correction and a
fresh validation replay. The [model API guide][api] shows the actual model
calls. The `check` command reads all seven YAML files and exercises seam
sampling, joint INT8 decoders and geometry correction.

The launcher runs each stage from the recipe directory or its saved copy.
Single-process steps use `python -m`. Distributed steps pass `--module` to
`torch.distributed.run`. To check an individual stage, run a module from
the same directory, for example `(cd "$RECIPE" && python -m joint.check_joint)`.
The joint trainer always imports the bundled loss and geometry modules.
Its optional `--geometry-root` argument must resolve to that same `joint/`
directory. No import path setup is required.

| Task | Implementation |
| --- | --- |
| Prepare and validate cached fields | [prepare_fields.py](prepare_fields.py) and [field_cache.py](training/displacement/field_cache.py) |
| Fit the spatial model and encode trajectories | [train_stage_1.py](training/train_stage_1.py) and [encode_backbone.py](encode_backbone.py) |
| Fit the temporal model | [train_temporal.py](train_temporal.py) |
| Build routes and train the residual branches | [build_routes.py](residual/build_routes.py), [cache_rollouts.py](residual/cache_rollouts.py) and [train_branch.py](residual/train_branch.py) |
| Select and refine the ensemble | [select_candidates.py](select_candidates.py), [train_joint.py](joint/train_joint.py) and [train_geo.py](geometry/train_geo.py) |
| Export and replay the selected model | [export_release.py](export_release.py) and [predict_release.py](predict_release.py) |

The vehicle launcher remains `train.py`. Stage modules use descriptive
names in this revision. Resume an older run with the launcher in its saved
snapshot so the source hashes and module names match the training record.

[api]: ../../../../../docs/api/models/partitioned_mesh.rst

## Model and checkpoint compatibility

The spatial stage uses `PartAutoencoder` from
`physicsnemo.experimental.models.partitioned_mesh.model`. The same module
provides `SpatialDetail`, `geometry_slots` and `add_routes` for training and
replay. The vehicle recipe maps physical part IDs to the 36 decoder heads
in [part_groups.json](part_groups.json). It stores the head order and slot
configuration in `specialist_spec` alongside the base architecture in
`ae_kwargs`.

The [checkpoint adapter](training/displacement/part_decoder.py) restores
the base autoencoder, the earlier grouped decoder or the current grouped
decoder with four detail slots per large patch. It builds the architecture
before loading `ae_state` strictly. The
[reference slot reader](training/displacement/spatial_detail.py) verifies
the release digest, CSR offsets, patch mask and node labels. This preserves
the ordered node routes without changing the saved weights.

The spatial encoder and temporal trainer read displacement caches through
[field_cache.py](training/displacement/field_cache.py). It verifies the
case, split, mesh digest, array dimensions and dtypes before either stage
reads the fields. The temporal validation panel covers 9,216 body nodes.
[Panels.decode](train_temporal.py) uses the public `prepare_decoder_context`
and `decode_frames` methods. Geometry projections are shared across cases,
while the decoder context uses the current case's speed features.

Joint training and geometry correction share the finite-element topology,
loss terms and sampling code. Joint scoring subtracts node predictions and
targets at input precision. Geometry selection subtracts them in FP64.
Both accumulate error sums in FP64.
The historical `joint.joint_topology.R12` import resolves to
`geometry.model_geo.GeometryCorrector`. Residual training, joint refinement
and replay use the same computation of tile means and frame differences
in [residual_network.py](residual/residual_network.py).

## Prepare a training host

- Follow the [vehicle setup](../../../README.md#prepare-the-example) for
  Linux, CUDA PyTorch, NCCL and the compatible Mamba extension.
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

## Check your GPUs

Choose any positive worker count up to the number of visible CUDA devices.
Run the following from the repository root after installing the dependencies.
Leave the scheduler's device mask in place on managed hosts.

```bash
RECIPE=examples/vehicle_crash/branch_decoder/recipes/MezSolver_carcrash_test
python "$RECIPE/train.py" preflight --num-gpus 2
```

The probe inspects each selected GPU, reports free memory and estimates the
joint and geometry field caches. It runs the Mamba forward and backward
kernels on each worker and checks NCCL communication. It needs no vehicle
data and creates no run. A successful probe cannot predict peak training
memory. For a CPU-only command preview, use `train --num-gpus 2 --dry-run`.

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
| `--num-gpus` | `NUM_GPUS` | `auto` selects all visible CUDA devices |
| `--global-batch-size` | — | `auto` uses the larger of 8 and the GPU count |
| `--precision` | — | `auto` uses BF16 when all selected GPUs support it natively, otherwise FP32 |
| `--cache-device` | — | `auto` checks free memory at allocation time |
| `--checkpoint-encoder` | — | Inherit `checkpoint_encoder` from Stage 1, off by default |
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
### Effective batch size

The spatial trainer samples one graph per active worker per microstep.
The temporal trainer samples one trajectory. Both average the gradients
over the requested number of real samples and synchronize once per update.
The learning rate schedule still advances once per optimizer update.

| GPUs | Samples per update by default | Microsteps per worker | Real samples in the last microstep |
| ---: | ---: | ---: | ---: |
| 1 | 8 | 8 | 1 |
| 2 | 8 | 4 | 2 |
| 3 | 8 | 3 | 2 |
| 4 | 8 | 2 | 4 |
| 8 | 8 | 1 | 8 |
| 12 | 12 | 1 | 12 |

Use `--global-batch-size workers` for one microstep per GPU, or pass an
integer at least as large as the GPU count. With three GPUs the default
schedule processes 3 + 3 + 2 real samples. The last worker synchronizes
with zero weight on the final microstep. The effective batch size applies
to spatial and temporal training only. Changing worker count can still
change sampling, reduction order, later-stage updates, runtime and accuracy.

### Memory and precision

For a pair of 48 GB GPUs, try the following settings with the separate
output and scratch directories above. This is a suggested configuration.
An end-to-end 48 GB vehicle run has yet to be verified.

```bash
python "$RECIPE/train.py" train --num-gpus 2 --checkpoint-encoder --cache-device cpu
```

- `--checkpoint-encoder` trades extra computation for lower activation
  memory in the spatial encoder. Use `--no-checkpoint-encoder` to disable it.
- `--cache-device cpu` keeps temporal targets, residual training arrays,
  joint fields and latents, and geometry frames on the host. The model
  still runs on CUDA. Allow extra RAM per worker and use fast local storage.
  With `auto` each optional allocation leaves at least 6 GiB or 20% of
  device capacity free, whichever is larger. Actual compute peaks vary.
- For limited host RAM, override `response_cache_mb` and `validation_cache_mb`
  in `conf/stage1.yaml`. Each worker has its own HDF5 cache. The original
  preset allows 65536 and 8192 MiB respectively. Try 4096 and 1024 first.
- `--precision fp32` disables BF16 autocasting and may require more GPU memory.
  `--precision bf16` requires native support on every selected GPU.
  Neither option removes the requirement for compatible CUDA kernels.
- Inspect `artifacts/spatial/completion.json` and
  `artifacts/trajectory/complete.json` for the actual global batch,
  accumulation steps and peak allocated CUDA bytes per rank.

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
count and environment. The launcher restores the recorded batch, cache,
precision and encoder options and rechecks the devices. Start a fresh run
in separate directories to change worker count. Use only trusted snapshots.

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
python "$OUTPUT_DIR/training_progress.py"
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

During replay, `bind_labels()` verifies `reference_slots.npz` and passes
the saved routing arrays to `bind_checkpoint(..., reference_slots=...)`
for the current dataset. Fresh training derives the slots from mesh geometry.

Set `VALIDATION_CASE` to an ID from the validation set. Retain the same
`VEHICLE_PARTITION` and PhysicsNeMo environment and load the scripts in the release.
The NPZ output contains displacements, node IDs, time grid and speed.

```bash
B="$OUTPUT_DIR/release"
export VEHICLE_PARTITION="${VEHICLE_PARTITION:-$PWD/examples/vehicle_crash/vehicle_partition}"
export WORK11="${MEZSOLVER_WORK:-$OUTPUT_DIR}"
export PARTS_GROUP_FILE="$B/source/part_groups.json"
DEST=$(mktemp -d "$OUTPUT_DIR/predict_XXXXXXXX")
(
    cd "$B/source" || exit 1
    python -B -m predict_release \
        --release "$B" --out "$DEST" --case "$VALIDATION_CASE" --predict-only
)
```

This entry point is restricted to the validation split. Historical releases
retain their original manifests and must use their matching frozen source.
Renaming a recipe does not establish numerical equivalence to earlier weights.
