# Train vehicle trajectory dynamics from scratch

This example starts with randomly initialized spatial and temporal networks. It uses the prepared 5,663-region vehicle mesh and predicts U1, U2 and U3. One command trains the spatial model, fits the latent statistics and trains the trajectory model in order.

## Prepare the environment and responses

From the repository root, follow the [PhysicsNeMo installation instructions](../../dynamics/README.md#install-and-run). Fetch the mesh assets with Git LFS and link the matching Toyota response directory next to the published manifest:

```bash
git lfs pull --include="dynamics/vehicle_partition/assets/**"
ln -s /path/to/prepared/vehicle_responses dynamics/vehicle_partition/training_hdf5
python dynamics/vehicle_partition/verify_partition.py
```

The response directory contains `cases/*.h5`, `Toyota_yaris_116_front_v4.h5`, `dataset_manifest.json`, `training_masks.h5` and `element_activity.h5`. The [partition guide](../../dynamics/vehicle_partition/README.md) describes the geometry and 92/12/12 train/validation/test split.

## Run

```bash
bash examples/vehicle_dynamics/train.sh
```

The default uses eight GPUs and writes to `dynamics/runs/reference/`. Set `OUTPUT_DIR` to use a different fresh run directory and `PYTHON` to select a Python interpreter. The reference configuration used eight H100 GPUs, BF16, fused AdamW, PyTorch 2.8.0 with CUDA 12.8 and seed 42.

| Order | Operation | Output under the run directory |
| --- | --- | --- |
| 1 | Train the spatial autoencoder and auxiliary one-step predictor for 500 epochs, 256 updates per epoch. Select the spatial checkpoint on validation. | `spatial/best.pt` |
| 2 | Fit population variances with that spatial model on 24 training cases, up to 256 regions per case and nine positive-time snapshots of each 31-frame trajectory. | `latent_statistics.pt` |
| 3 | Freeze the spatial model and train the temporal predictor from epoch one for 900 epochs, 256 updates per epoch. | `trajectory/best.pt`, `trajectory/last.pt`, `trajectory/history.jsonl` |

Each trajectory update samples four different future frames uniformly from the 30 available times. The latent loss retains variance normalization and late-frame weighting. The temporal model uses hidden width 192, state dimension 32, four state-space blocks, two spatial exchange layers and a same-time region update between blocks. The validation panel contains 222 regions. The selected epoch and final errors can vary between full training runs.

## R08 whole-part training

R08 uses a separate 5,055-region partition and an eight-rank schedule of
spatial training, latent statistics, trajectory training and joint refinement.
Use the R08 partition directory containing its original manifest, assets and
mounted response dataset. The repository's 5,663-region partition supports
the reference example above. The training code uses the R08 hybrid node
loss and circular-assembly sampling and edge supervision.

After installing the models from `dynamics/physicsnemo` as described in the
[installation instructions](../../dynamics/README.md#install-and-run), start
a fresh run from the repository root:

```bash
VEHICLE_PARTITION=/path/to/R08/source/dynamics/vehicle_partition \
OUTPUT_DIR=/path/to/new/runs PYTHON=/path/to/python \
bash examples/vehicle_dynamics/r08/launch.sh
```
