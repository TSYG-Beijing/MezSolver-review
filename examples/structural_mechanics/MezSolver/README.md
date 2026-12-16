# Three-stage displacement prediction with MezSolver

Train a spatial autoencoder and a temporal predictor on a fixed finite-element
mesh, evaluate three displacement components, and export PhysicsNeMo models.
The CPU example generates its own data and needs no vehicle files or GPU.
For the full vehicle workflow, see the [vehicle example](../../vehicle_crash/README.md).

## Run all three stages on CPU

Follow the [installation steps](../../../README.md#install-the-models) and run
these commands from the repository root. Start in a fresh example directory.
The exporter requires an unused output path.

```bash
cd examples/structural_mechanics/MezSolver
python generate_data.py --output demo_data
python train.py --stage all
python evaluate.py --manifest demo_data/manifest.json \
    --checkpoint runs/stage3/best.pt --split test --full-mesh \
    --output runs/stage3/test_components.json
python export.py --checkpoint runs/stage3/best.pt --output exported_stage3
```

[generate_data.py](generate_data.py) builds four annuli on a shared mesh
with 192 nodes and 24 patches. The four cases use the same five irregularly
spaced times. Two cases train the model, one selects checkpoints and one
tests the selected model. The [data specification](DATA_FORMAT.md) describes
how to prepare another fixed mesh and its simulation histories.

[train.py](train.py) runs one epoch with two optimizer steps per stage by
default. This short run checks the workflow. [evaluate.py](evaluate.py)
reports reconstruction and forecast errors in `runs/stage3/test_components.json`.
[export.py](export.py) writes the models used in the
[Python inference example](../../../docs/api/models/MezSolver.rst#predict-with-a-trained-model).

## Training order and checkpoint handoff

To run the stages separately, use the commands below in order on fresh
outputs. Keep the mesh, split and normalization fixed.

| Command | Default recipe | Input | Parameters updated |
| --- | --- | --- | --- |
| `python train.py --stage 1` | [stage_1.yaml](config/stage_1.yaml) | Training fields | Spatial autoencoder and auxiliary one-step predictor |
| `python train.py --stage 2` | [stage_2.yaml](config/stage_2.yaml) | `runs/stage1/best.pt` | Temporal state-space model |
| `python train.py --stage 3` | [stage_3.yaml](config/stage_3.yaml) | `runs/stage2/best.pt` | Temporal model, spatial decoder and optional dynamics corrector |

[Stage 1](displacement/spatial_training.py) pools core nodes into patch
tokens with surrounding nodes providing context. It reconstructs observed
fields and forecasts the next state from two observations.
[Stages 2 and 3](displacement/temporal_training.py) share a training loop.
Stage 2 freezes the spatial model and predicts trajectories from the initial
field, time grid and known conditions. The CPU recipe enables exchange
between neighboring regions. Stage 3 loads both models and keeps
the encoder frozen by default. The supplied Stage 3 recipe also enables
dynamics correction, contact and seam supervision.

### Configure a run

Use `--config-dir DIRECTORY` to select the three YAML files named above.
Paths inside the files resolve from the working directory. For `--stage all`,
each stage must use the same manifest and device. Shared flags such as
`--epochs` apply to all three stages. Use `--output-dir runs/second` to
create another run with subdirectories `stage1`, `stage2` and `stage3`.
The launcher updates the checkpoint paths automatically. It checks that all
three output directories are unused before starting Stage 1.

For a single stage, use `--config FILE` for a custom YAML and `--output`
for its output directory. CLI options override YAML values. After the CPU
run, try two epochs in a separate output directory.

```bash
python train.py --stage 1 --config config/stage_1.yaml \
    --epochs 2 --output runs/stage1_long
```

Use `--no-config` for a single stage with all inputs supplied on the command
line. The [distributed training example](#distributed-training-with-prepared-data)
uses this mode for an external dataset. Run `python train.py --help` for
launcher options and `python train.py --stage 2 --help` for Stage 2 options.

### Inspect or resume a run

| File in each stage directory | Contents |
| --- | --- |
| `best.pt` and `last.pt` | Validation-selected checkpoint and latest resumable checkpoint |
| `completion.json` | Best epoch and validation score |
| `history.jsonl` and `validation.json` | Epoch scores, optimizer steps and latest validation report |
| `config.json` and `source_manifest.json` | Resolved settings and source file hashes |
| `parent_checkpoint.json` | SHA-256 of the selected input checkpoint for Stages 2 and 3 |

Resume an interrupted run with the original source revision and worker
count. The trainer checks source hashes, which change when modules move.
Use the same device, precision and CPU thread count for numerical comparisons.
For example, `python train.py --stage 2 --resume runs/stage2/last.pt`
resumes the second stage of an interrupted default run.

### Run the tests

From this example directory, run the tests with temporary synthetic inputs.

```bash
python -m pip install pytest
python -m pytest -q --confcutdir=. tests
```

## Shared model and training code

The installed model provides [patch assembly](../../../physicsnemo/experimental/models/MezSolver/preprocessing/graph.py),
[physical losses](../../../physicsnemo/experimental/models/MezSolver/training/physical_losses.py)
and [trajectory prediction](../../../physicsnemo/experimental/models/MezSolver/training/trajectory.py).
The two examples share the [dataset reader](mezsolver_training/data.py),
[Stage 1 settings](mezsolver_training/spatial_config.py),
[spatial objective](mezsolver_training/spatial_objective.py),
[batch prefetcher](mezsolver_training/prefetch.py) and
[checkpoint helpers](mezsolver_training/runtime.py) in this directory.
Run Python from this example directory to import `mezsolver_training`.
The generic example defines its own [temporal objective](displacement/temporal_objective.py).
The vehicle example adds part-specific decoders and three residual branches.

## Optional physical losses

Each weight defaults to zero. Training logs report the unweighted mean of
each enabled term. Checkpoint selection uses the same validation score
regardless of which terms are enabled.

| CLI weight | Quantity compared to simulation |
| --- | --- |
| `--deformation-weight` | Squared Frobenius error of the deformation gradient F = I + ∂u/∂X. Least squares on reference edges resolves the tangent plane for a flat shell or the axial component for a straight beam. |
| `--deformation-rate-weight` | Velocity error between consecutive frames using their actual time interval. Scale the velocity by `--rate-scale-mm-s` (default 1,000 mm/s) before computing component MSE. |
| `--spatial-gradient-weight` | Error in the displacement difference across an edge divided by its reference length. |

Each term excludes wall nodes. The tensor fit requires all three components
at both endpoints. Edge and velocity terms use per-component masks. Stage 1
computes velocity from the current reconstruction and one-step prediction.
Later stages use the forecast at the selected time and the previous time.
The joint stage includes the correction in these fields. Inference needs
only the initial field for trajectory prediction.

## Evaluate and export

The CPU run above evaluates the Stage 3 test trajectory on the full mesh.
To inspect the Stage 1 validation panel separately, run

```bash
python evaluate.py --manifest demo_data/manifest.json \
    --checkpoint runs/stage1/best.pt --split val --frames 2 3 4 \
    --output runs/stage1/components.json
```

The evaluator reports RMSE in millimeters and relative L2 for U1, U2 and U3
over valid node-frame pairs. It compares reconstruction with forecasts from
two observations in Stage 1 or from the initial field in Stages 2 and 3.
This Stage 1 command uses 20 validation nodes at three times. The Stage 3
test uses 192 test nodes at four times. Use the same split, mesh scope and
target frames to compare stages. Only `--split test` reads the test case.

Each export includes `autoencoder.mdlus`. The other files depend on the stage.

| Stage | Additional files |
| --- | --- |
| 1 | `one_step.mdlus` |
| 2 or 3 | `temporal.mdlus`, `trajectory_clock.json` |
| 3 with correction | `dynamics_correction.mdlus`, `correction_topology.pt` |

Use [load_trajectory_bundle](displacement/prediction_bundle.py) with the
original mesh and normalization. It checks the manifest signature when
available, restores the training clock and loads the models through
`from_checkpoint`. For a single component, call the class method directly,
such as `PartitionAutoencoder.from_checkpoint("autoencoder.mdlus")`.
When querying a full trajectory or prefix manually, pass the clock's
`temporal_reference_time` as `time_scale`. A null clock on an older model
requires the original full case duration.

## Optional latent normalization

Use [fit_latent_statistics.py](preprocessing/fit_latent_statistics.py)
to estimate latent variances from the Stage 1 checkpoint and training split.

```bash
python -m preprocessing.fit_latent_statistics --checkpoint runs/stage1/best.pt \
    --manifest demo_data/manifest.json --output runs/stage1/latent_stats.pt
```

For Stage 2 or 3, add `--latent-var-normalize --latent-stats runs/stage1/latent_stats.pt`
to the training command to normalize the latent loss. Fit the statistics
on training cases with the exact Stage 1 checkpoint used by this run.
Each worker checks the file digest. A resumed run accepts a new path
only if the file contents match.

## Optional fused selective scan on CUDA

See [optional dependencies](../../../docs/optional-dependencies.md)
for the upstream extras and the separate PyMetis installation.

When creating a Stage 2 model, `--device cuda` defaults to the fused selective
scan from `mamba_ssm`, and `--device cpu` selects the PyTorch `parallel` scan.
Use `--scan-backend parallel` for the PyTorch implementation on CUDA.
On Linux with CUDA-enabled PyTorch and a matching CUDA toolkit, install
the optional Mamba backend from this example directory.

```bash
python -m pip install --no-build-isolation -r requirements-mamba.txt
python -m mezsolver_training.scan_check
```

The check accepts `--width`, `--state-dim` and `--frames`. Its default
precision is `bf16`. Pass `--precision fp32` to check FP32. To compare the
CUDA kernel's output and gradients with the PyTorch reference, run

```bash
python -m pytest -q --confcutdir=. tests/test_temporal_recipe.py -k cuda_selective_scan
```

Training and evaluation bind the kernel automatically. Resuming Stage 2
and starting Stage 3 restore the checkpoint backend. A conflicting Stage 2
`--scan-backend` on resume raises an error.

After loading a fused `.mdlus` file, call `configure_scan_backend(model)`
from the [shared backend module](../../../physicsnemo/experimental/models/MezSolver/training/scan_backend.py).
To run without the extension, construct the temporal model with its saved
architecture and `scan_backend="parallel"`, then load the same state
dictionary strictly.

## Distributed training with prepared data

Set the four paths below to the prepared assets and an output directory,
then run the distributed trainer. This example's data locations and case
splits are carried by the manifest. Relative paths in the manifest resolve
from its own directory.

All three commands use one process per visible GPU by default. Set
`export NUM_GPUS=2` to select two workers or `export NUM_GPUS=1` for one.
Use `CUDA_VISIBLE_DEVICES` to select specific cards on an unmanaged host.
Keep the worker count fixed when resuming a stage. For the Stage 1 preset,
add `--precision fp32` on GPUs without native BF16 support.

```bash
export MANIFEST=/path/to/data/manifest.json
export ASSEMBLY_GROUPS=/path/to/data/wheel_training_groups.npz
export PANEL=/path/to/data/validation_patches.json
export OUTPUT=/path/to/run
torchrun --standalone --nproc-per-node="${NUM_GPUS:-gpu}" \
    train.py --stage 1 --no-config \
    --preset circular-assembly-supervised \
    --manifest "$MANIFEST" --circular-assembly-groups "$ASSEMBLY_GROUPS" \
    --val-patch-ids-file "$PANEL" --output "$OUTPUT"
```

To resume Stage 1, add `--resume "$OUTPUT/last.pt"` to the same command.
For Stages 2 and 3, replace `--initial-checkpoint` with `--resume` and
the path to that stage's `last.pt`.

The Stage 1 preset runs 500 epochs of 256 optimizer steps with 16 regions
per rank, BF16 and an initial learning rate of 0.0003. It combines
reconstruction with next-latent and decoded one-step terms weighted by 0.1
and 0.02. Node and material exponents are 1. With probability 0.4, a draw
requests the patches of one circular assembly. Interior and interface edge
terms have weights 0.2 and 0.1. The `wheel-supervised` preset and
`--wheel-*` aliases remain available for older commands.

On CUDA, `--prefetch-graphs` prepares one additional graph per rank on CPU.
The optional spatial loss can cache edge directions and lengths up to
40 MiB per rank. Use `--no-prefetch-graphs` for synchronous loading.
Within a step, the decoder can reuse the graph's embeddings, queries and
coordinate biases across frames. Rebuild the [decoder context](../../../docs/api/models/MezSolver.rst#further-api-details)
when the graph, weights, device or precision change.

Run the remaining stages in order. Adjust the example budgets of 900
and 200 epochs to your data. The output directories must be unused.

```bash
torchrun --standalone --nproc-per-node="${NUM_GPUS:-gpu}" \
    train.py --stage 2 --no-config \
    --manifest "$MANIFEST" --initial-checkpoint "$OUTPUT/best.pt" \
    --output runs/stage2 --device cuda --epochs 900 --spatial-layers 2 \
    --temporal-layers 2 --region-attention-heads 4 --region-attention-width 64 \
    --dynamic-region-exchange --circular-assembly-groups "$ASSEMBLY_GROUPS" \
    --circular-assembly-sampling-prob 0.4 \
    --circular-assembly-edge-weight 0.2 --circular-assembly-interface-weight 0.1
torchrun --standalone --nproc-per-node="${NUM_GPUS:-gpu}" \
    train.py --stage 3 --no-config \
    --manifest "$MANIFEST" --initial-checkpoint runs/stage2/best.pt \
    --output runs/stage3 --device cuda --epochs 200 --unfreeze decoder \
    --circular-assembly-groups "$ASSEMBLY_GROUPS" \
    --circular-assembly-sampling-prob 0.4 \
    --circular-assembly-edge-weight 0.2 --circular-assembly-interface-weight 0.1
```

## Optional seam supervision

Use `--seam-weight` for the displacement difference across an active edge
and `--seam-gradient-weight` for the difference per unit reference length.
These terms apply to edges crossing partitions within a single shell region.
Set the seam and circular-assembly sampling probabilities separately.
[build_seams.py](preprocessing/build_seams.py) rebuilds the seam catalog from
the mesh and shell mapping. Try the synthetic files below. For a new mesh,
substitute its own files and pass the output to `--seam-edges`.

```bash
python -m preprocessing.build_seams --mesh demo_data/mesh.npz \
    --mapping demo_data/shell_topology.h5 --output rebuilt_seams.npz
```

## Optional concentric wheel partitions

For an external wheel, prepare an NPZ with reference coordinates (`points`),
shell connectivity (`cells`) and two bead point clouds (`bead_a`, `bead_b`).
[wheel_rings.py](preprocessing/wheel_rings.py) fits the axle and assigns
nodes and cells to radial bands. Specify the boundaries in the same units
as the coordinates, here millimeters.

```bash
python -m preprocessing.wheel_rings --input wheel_reference.npz \
    --boundaries 90 150 208 250 285 --output wheel_bands.npz
```

The output contains one-based ring labels within that wheel. During mesh
preparation, assign each wheel unique geometric IDs, combine them with the
other mesh regions, and compact node IDs for use as training patches.
The recipe consumes this prepared mesh and its circular-assembly edge groups.
