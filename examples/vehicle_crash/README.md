# MezSolver_carcrash_test

This fixed-mesh example forecasts three displacement components over 150 ms of
frontal impact. The initial mesh, prescribed speed and frame-zero observations
are available at prediction time. Only the training and validation sets take
part in fitting and model selection. The split contains 92 training, 12
validation and 12 test trajectories.

- [Training recipe and YAML options](branch_decoder/recipes/MezSolver_carcrash_test/README.md)
- [Mesh partitioning and visualizations](vehicle_partition/PARTITIONING.md)
- [Reference release and measured errors](MezSolver_carcrash_test.json)
- [Data contract](../structural_mechanics/partitioned_mesh_displacement/DATA_FORMAT.md)
- [CPU example with synthetic data](../structural_mechanics/partitioned_mesh_displacement/README.md)

## Run the released model

[Download the English inference package][zip] (1.11 GB) or open the
[release page][release]. Extract the ZIP and enter `MezSolver_carcrash_test`.
It includes the backbone, three residual branches, the geometry corrector,
the matching inference scripts, the finite-element mesh and its topology.
The included sample uses only the initial state at **46.7 km/h**.

With Python 3.11 or newer, install PyTorch for your machine and follow
`ENVIRONMENT.md` in the extracted directory. The sample ran on CPU with
NVIDIA PhysicsNeMo 2.2.2. Run these commands from the extracted directory.

```bash
python -B verify_release.py --model model --benchmark benchmark
python -B predict.py --device cpu --check
python -B predict.py --device cpu --out prediction.npz
```

The first command checks 98 model files and recomputes the seven archived
test metrics. The second loads the networks and verifies the mesh and node
assignments. The third writes a new NPZ file of about 542 MB. Its
`displacement_mm` array has shape `(30, 1488757, 3)` and follows `node_ids`
in solver order. The first prediction is at 5 ms and the last at 150 ms.
For GPU inference, see the CUDA and Mamba requirements in `ENVIRONMENT.md`.

To verify the download before extraction, save the [SHA-256 file][checksum]
beside the ZIP and run `sha256sum -c MezSolver_carcrash.zip.sha256`.
On Windows, run `Get-FileHash .\MezSolver_carcrash.zip -Algorithm SHA256`
and compare its output with the [recorded digest](reference/MezSolver_carcrash.zip.sha256).

## Which checkpoint produced the benchmark?

The figures and seven test metrics come from the [original evaluation](reference/original.json)
of 12 held-out trajectories. The [English edition](MezSolver_carcrash_test.json)
keeps the same learned weights. Translating the labels for 918 parts across 36
groups changed the checkpoint metadata and dependent file hashes. The
[conversion record](reference/conversion.json) lists both sets of hashes.
All 3,433 tensor storage blocks matched byte for byte.

In a separate [CPU comparison](reference/parity.json), both editions produced
identical displacement arrays for the bundled sample. The largest difference
across 133,988,130 components was 0 mm. This check covers one trajectory.
The full 360-frame benchmark uses the original archived results.

Use the matching `model/source` and `vehicle_partition` in the ZIP for
inference. The training recipe below creates a new release with its own
source hashes. The complete simulation histories must be supplied separately.

[zip]: https://github.com/TSYG-Beijing/MezSolver-review/releases/download/MezSolver_carcrash_test/MezSolver_carcrash.zip
[release]: https://github.com/TSYG-Beijing/MezSolver-review/releases/tag/MezSolver_carcrash_test
[checksum]: https://github.com/TSYG-Beijing/MezSolver-review/releases/download/MezSolver_carcrash_test/MezSolver_carcrash.zip.sha256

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
