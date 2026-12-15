# MezSolver_carcrash_test

This fixed-mesh example forecasts three displacement components over 150 ms of
frontal impact. The initial mesh, prescribed speed and frame-zero observations
are available at prediction time. Only the training and validation sets take
part in fitting and model selection. The split contains 92 training, 12
validation and 12 test trajectories.

- [Training recipe and YAML options](branch_decoder/recipes/MezSolver_carcrash_test/README.md)
- [Reference release and measured errors](MezSolver_carcrash_test.json)
- [Data contract](../structural_mechanics/partitioned_mesh_displacement/DATA_FORMAT.md)
- [CPU example with synthetic data](../structural_mechanics/partitioned_mesh_displacement/README.md)

## Check the reference model

The named record identifies an existing, frozen release by SHA-256. Its internal
identifiers and source files remain part of its original signature. Use the
original environment and archived sources for inference with those weights.
Use the frozen release's original dataset manifest and part labels as well.
The English labels in this revision preserve the decoder routing and node
ownership, but the translated cabin metadata changes the manifest digest.
The [original partition files](https://github.com/TSYG-Beijing/MezSolver-review/tree/e0a358172387e18b26fd8fd1e9a08a34e7e7c145/examples/vehicle_crash/vehicle_partition)
remain available for replay with the frozen checkpoint.
The updated recipe records its own model and configuration hashes on each run.

To check a local reference release without loading any tensors, point
`REFERENCE_MODEL` at the directory containing `model.json` and `SHA256SUMS`.
Run from the repository root using Python 3.11 or newer.

```bash
python examples/vehicle_crash/verify_release.py --model "$REFERENCE_MODEL"
```

If you have the reference CSV files, use `--benchmark /path/to/benchmark`
with or without `--model`. The verifier recomputes seven metrics using all 360
frame records. Position RMSE uses the squared norm of the displacement vector
error. Magnitude RMSE uses the squared difference of displacement lengths.
The two quantities have different physical meanings.

## Prepare the example

Use the [review installation guide](../../README.md#install-the-models).
Use the synthetic training example for CPU development. Full vehicle
training requires a Linux host with eight CUDA GPUs, NCCL, BF16 support, a
suitable CUDA toolkit and the matching selective scan extension.

```bash
GEN=examples/structural_mechanics/partitioned_mesh_displacement
python -m pip install -r "$GEN/requirements.txt"
python -m pip install --no-build-isolation -r "$GEN/requirements-mamba.txt"
python "$GEN/displacement/scan_backend.py" --width 192 --state-dim 32 --frames 31
```

Supply the 13 [mesh assets](vehicle_partition/README.md) under
`examples/vehicle_crash/vehicle_partition/assets/`. In a review checkout
with Git LFS pointers, first run the following command.

```bash
git lfs pull --include="examples/vehicle_crash/vehicle_partition/assets/*"
```

The [manifest](vehicle_partition/manifest.json) specifies the ordering,
normalization and split. Supply the HDF5 responses under `training_hdf5`.
The input directory must contain `dataset_manifest.json`,
`Toyota_yaris_116_front_v4.h5`, `training_masks.h5`, `element_activity.h5` and
a separate `cases/<case_id>.h5` for each of the 116 cases. With `TOYOTA_DATA`
set to the absolute path of that directory, run the following once.

```bash
PART=examples/vehicle_crash/vehicle_partition
python "$PART/verify_partition.py"
ln -s "$TOYOTA_DATA" "$PART/training_hdf5"
```

Supply `graph.json` and `graph.npz` separately as described in the recipe.
The launcher checks the topology before it begins training.

## Launch

Run the synthetic checks with the dependencies listed in the recipe. For a
new training run set `TOPOLOGY_DIR`, `WORK11` and `OUTPUT_DIR` first. Use fresh
output and cache directories so the frozen reference stays intact.

```bash
RECIPE=examples/vehicle_crash/branch_decoder/recipes/MezSolver_carcrash_test
bash "$RECIPE/train.sh" check
bash "$RECIPE/train.sh" train
```
