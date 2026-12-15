# MezSolver_carcrash_test

This recipe trains a whole-vehicle displacement model from random initialization.
It fits 92 frontal impacts and selects checkpoints on 12 validation cases. The
remaining 12 cases are reserved for testing. The rollout takes a reference mesh,
a prescribed impact speed and the frame-zero state. It predicts 30 frames of
three-dimensional displacement in millimetres, every 5 ms through 150 ms.

## CPU checks

Run these commands at the repository root with Bash, Python 3.11 or later,
NumPy, PyTorch and OmegaConf. The checks run without vehicle data or weights.

```bash
RECIPE=examples/vehicle_crash/branch_decoder/recipes/MezSolver_carcrash_test
export PYTHON=python3
bash "$RECIPE/train.sh" check
"$PYTHON" -B -m unittest discover -s "$RECIPE/tests" -v
```

The launcher parses all seven YAML files and runs synthetic checks for seam
sampling, joint INT8 decoder training and geometry correction. The unit tests
exercise argument handling, seed checks, source archiving and configuration
changes. Neither check trains the complete model.

## Prerequisites for training

- Use the [vehicle example](../../../README.md#prepare-the-example) to prepare
  the Linux environment, including CUDA PyTorch, NCCL, Mamba and OmegaConf.
  Follow the [installation guide](../../../../../README.md#install-the-models)
  to install PhysicsNeMo with
  `physicsnemo.experimental.models.partitioned_mesh.model`. The launcher
  checks this import before creating its run directories.
- Use Bash, GNU coreutils and `flock`. The distributed launchers start eight
  workers on one host. The reference training used eight H100 80 GB GPUs
  with BF16 support. Allow more than 243 GiB of temporary workspace. A fast
  local disk can replace shared memory.
- Prepare the [vehicle partition](../../../vehicle_partition/README.md) and
  its matching HDF5 trajectories, masks, element activity, mesh, signed
  distance fields, material weights, wheel groups and validation patches.
- Set `TOPOLOGY_DIR` to a directory with the matching finite-element
  `graph.json` and `graph.npz`, such as `release/topology/` in a matching
  model package. The launcher checks the graph SHA-256. The partition file
  `mesh_5055.npz` describes a different graph. No prior weights are needed.

Supply the dataset and topology separately. The source distribution excludes
the original cases, graph payloads, training caches and learned weights.
For the trained reference model, use the separate
[English inference package](../../../README.md#run-the-released-model).

## Launch a fresh run

Choose two distinct, unused absolute paths for the persistent results and
temporary workspace. Run the launcher once from an ordinary Bash process.
It starts the distributed workers itself.

```bash
export VEHICLE_PARTITION="$PWD/examples/vehicle_crash/vehicle_partition"
export TOPOLOGY_DIR=/path/to/model/topology
export OUTPUT_DIR="$PWD/runs/MezSolver_carcrash_test"
export WORK11=/dev/shm/MezSolver_carcrash_test
bash "$RECIPE/train.sh" train
```

The top-level launcher accepts only `check` or `train`. With no arguments it
runs `train`. Edit the files in [conf](conf) before launching a new run.
The individual spatial, temporal, joint and geometry Python entry points
accept `--config`, with explicit stage arguments taking precedence over YAML.
The residual trainer takes a positional YAML path. Stage 1 and the three
residual branches require seed `20261214` for this training protocol.
Temporal, joint and geometry stages use their own configured seeds.

| Stage | Configuration | Default training and selection |
| --- | --- | --- |
| Routing | [route.sh](route.sh) | Build parent16, part16 and oblique16 routes and sample paired physical edges. |
| Spatial | [stage1.yaml](conf/stage1.yaml) | Use the circular assembly supervision preset for 120 epochs of 32 updates. |
| Temporal | [temporal.yaml](conf/temporal.yaml) | Encode the trajectories and train a Mamba predictor for 10,000 updates. |
| Residual | [A](conf/fullA.yaml), [B](conf/fullB.yaml), [C](conf/fullC.yaml) | Share speed perturbations across paired endpoints and compare the two quantized candidates on validation data. |
| Joint | [joint.yaml](conf/joint.yaml) | Freeze temporal states and jointly refine 24 spatial decoders for six epochs. |
| Geometry | [geometry.yaml](conf/geometry.yaml) | Train for 20 epochs with a 6 mm correction bound. Select using validation displacement and geometry metrics. |
| Release | [finish1214.sh](finish1214.sh) | Recompute all 12 validation trajectories from frame zero and check 390 metrics against the selected candidate. |

The launcher copies the recipe into the run directory, records the YAML
values and SHA-256 hashes in `runtime/recipe.json` and archives the imported
model sources in `runtime/partitioned_mesh/`. Python continues to import the
installed PhysicsNeMo package. A mismatch between the archived and installed
model sources fails verification. Routing runs before backbone training in
this launcher. The residual-only utilities write a separate package under
`$WORK11/release` with `scope=residual`. Use `scope=vehicle` for the final
whole-vehicle model, including any selected geometry correction.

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
source "$B/source/env11.sh"
DEST=$(mktemp -d "$OUTPUT_DIR/predict_XXXXXXXX")
"$PYTHON" -B "$B/source/inference1214.py" \
    --release "$B" --out "$DEST" --case "$VALIDATION_CASE" --predict-only
```

This entry point is restricted to the validation split. Historical releases
retain their original manifests and must use their matching frozen source.
Renaming a recipe does not establish numerical equivalence to earlier weights.
