# Three-stage displacement prediction with MezSolver

This example learns three displacement components on a fixed finite-element
mesh. A graph encoder uses surrounding mesh nodes to give each region local
context. Only the region's core nodes contribute to its pooled latent tokens.
A node query attends to those tokens and a region-conditioned residual decoder
reconstructs the displacement. A second model uses two observed latent states
and the physical time intervals to forecast the next state.

The included generator creates all the files needed for a small CPU run.
The [data specification](DATA_FORMAT.md) covers prepared meshes with mixed
elements and overlapping physical memberships.

See the [model API and call sites][api] for the exact encoder, predictor and
decoder calls, including inference with the exported models. This synthetic
example generates its own mesh and needs no vehicle topology files.

[api]: ../../../docs/api/models/MezSolver.rst

## Training order and checkpoint handoff

| Order | Entry point | Input | Parameters updated |
| --- | --- | --- | --- |
| 1. Spatial training | `train_stage_1.py` | Prepared mesh and training cases | Spatial autoencoder and auxiliary one-step predictor |
| 2. Trajectory prediction | `train_stage_2.py` | Stage 1 validation-selected `best.pt` | Temporal state-space model |
| 3. Joint refinement | `train_stage_3.py` | Stage 2 validation-selected `best.pt` | Temporal model and spatial decoder by default |

Stage 1 reconstructs each observed field and uses two observed latent states to
supervise a one-step forecast. Stage 2 loads the spatial encoder and decoder,
freezes them and initializes a separate trajectory model. Given the initial
field, physical time grid and known conditions, that model predicts the
trajectory without reading later response fields. Stage 3 inherits both
models from Stage 2 and can refine how trajectory states decode to nodal
displacements. Its default keeps the encoder frozen. A mesh and data split
must remain consistent across all three stages.

## Run all three stages on CPU

Follow the [review installation steps](../../../README.md#install-the-models).
Then change to this example directory from the review repository root.

```bash
cd examples/structural_mechanics/partitioned_mesh_displacement
```

Run the following commands from the example directory. The generator
writes one shared mesh of four annuli with 192 nodes and 24 patches. The
four cases use the same five irregularly spaced times. Two cases train the
model, one selects checkpoints and one tests the selected model. Use a new
or empty directory for `demo_data` and fresh output directories for each stage.
Each YAML recipe runs two optimizer steps in one epoch on CPU.

```bash
python make_synthetic_data.py --output demo_data
python train_stage_1.py --config conf/stage1.yaml
python train_stage_2.py --config conf/stage2.yaml
python train_stage_3.py --config conf/stage3.yaml
```

Each trainer writes a validation-selected `best.pt` and a resumable `last.pt`
to its own directory under `runs/`. Stage 2 uses `--dynamic-region-exchange`
to update neighboring regions at the same time between the first two
state-space blocks. Stage 3 inherits the temporal architecture and weights
from the Stage 2 checkpoint.

Explicit command-line flags override YAML values. To start an independent
two-epoch experiment after running the demo, use
`python train_stage_1.py --config conf/stage1.yaml --epochs 2 --output runs/stage1_long`.
Paths in a recipe resolve from the working directory.
For a longer run, copy the recipes and adjust the schedule, input paths
and output directories for your dataset.

Each stage writes resolved settings to `config.json` and source hashes to
`source_manifest.json`. Check `history.jsonl` for the validation score and
cumulative optimizer steps at each epoch. The best epoch and its score are
in `completion.json`. The latest validation report in `validation.json` can
refer to a later epoch. For Stages 2 and 3, `parent_checkpoint.json` records
the SHA-256 of the selected input checkpoint. Keep the same device, precision
and CPU thread count when checking numerical reproducibility. Resume an
interrupted run with its original source revision and worker count. The
trainer checks its source hashes, which change with the package rename.
Existing model weights can still be loaded for inference as described below.

To check the example with temporary synthetic inputs, run the following
commands from the example directory. The directory boundary keeps the
standalone run independent of PhysicsNeMo's repository-wide pytest plugin.

```bash
python -m pip install pytest
python -m pytest -q --confcutdir=. tests
```

Import the model classes from the package's public entry point.

```python
from physicsnemo.experimental.models.MezSolver.model import (
    OneStepPredictor,
    PartitionAutoencoder,
    TemporalPredictor,
)
```

Implementation modules such as `layers`, `spatial` and `selective_scan` stay
internal to the model package. The input manifest, mesh arrays and simulation
data reader retain their existing formats.

## Optional physical losses

Each trainer adds the following terms to its existing objective. Each weight
defaults to zero. Training logs report the unweighted mean of each enabled
term. The validation score used to select a checkpoint keeps its existing
definition, so enabling a term leaves that comparison interpretable.

| CLI weight | Quantity compared to simulation |
| --- | --- |
| `--deformation-weight` | The deformation gradient tensor (F = I + ∂u/∂X), fitted at decoded body nodes by least squares from incident reference mesh edges. The loss is the mean squared Frobenius norm of the tensor difference. An approximately planar shell stencil constrains its resolved tangent directions, and a collinear beam stencil constrains its axial direction. |
| `--deformation-rate-weight` | Nodal velocity obtained by differencing displacements across consecutive simulation frames using the actual time interval in seconds. The component MSE is divided by the square of `--rate-scale-mm-s` (default 1,000 mm/s). This measures displacement rate. |
| `--spatial-gradient-weight` | Directional displacement change between two decoded endpoints divided by their undeformed edge length. The loss averages squared errors over valid edge components. It preserves local variations that can average out in the tensor fit. |

The spatial terms use the fixed reference mesh and valid endpoint labels for
each frame. The tensor fit requires all three components at both endpoints;
the edge and velocity objectives use per-component masks. Wall nodes are
excluded. The separate wheel, active-shell seam and contact objectives keep
their own catalogs and masks. Stage 1 measures spatial errors on the
reconstruction and the enabled one-step prediction, and computes velocity
between the decoded current frame and the one-step prediction. Stages 2 and 3
use forecast fields for the selected times and the immediately preceding
simulation frame for each velocity. The joint stage applies the correction
network to the relevant future fields. Velocity supervision requires no
future simulation inputs at inference.

## Evaluate and export

```bash
python evaluate_components.py --manifest demo_data/manifest.json \
    --checkpoint runs/stage1/best.pt --split val --frames 2 3 4 \
    --output runs/stage1/components.json
python evaluate_components.py --manifest demo_data/manifest.json \
    --checkpoint runs/stage3/best.pt --split test --full-mesh \
    --output runs/stage3/test_components.json
python export_models.py --checkpoint runs/stage3/best.pt --output exported_stage3
```

The evaluator pools valid node-frame pairs and reports RMSE in millimeters
and dimensionless relative L2 for U1, U2 and U3. Stage 1 compares
reconstruction with a one-step forecast from the previous two observations.
For Stage 2 or 3 it compares reconstruction with the trajectory predicted
from the initial field. Use the same mesh scope and target frames when
comparing stages. The two commands above illustrate different evaluation
scopes. The first uses the fixed 20-node validation panel at three times.
The second uses all 192 nodes on the held-out test case at four times.
Only the explicit `--split test` evaluation uses that case.

With dynamics correction enabled, export also writes `dynamics_correction.mdlus`
and `correction_topology.pt`. Load the exported bundle with
`displacement.prediction_bundle.load_trajectory_bundle` and pass its
correction module to `predict_trajectory` for Stage 3 inference.
Each export contains `autoencoder.mdlus` and either `one_step.mdlus`
(Stage 1) or `temporal.mdlus` (Stages 2 and 3). To read exports from an
earlier package layout, call `from_checkpoint` on the model class, for
example `PartitionAutoencoder.from_checkpoint("autoencoder.mdlus")`.
The trajectory loader uses this approach for each component. Supply the
mesh preprocessing, physical time grid and normalization statistics from
the training dataset.

For Stage 2 and Stage 3 the export also writes `trajectory_clock.json`. Pass
its `temporal_reference_time` as the predictor's `time_scale` argument when
querying a full trajectory or its prefix. A null clock identifies historical
per-case normalization and requires the original full case duration at inference.
The clock file preserves the training checkpoint's `manifest_signature` when
available. `load_trajectory_bundle` checks it against the dataset before loading
weights. Older exports without a signature cannot verify dataset identity.
Exporting a correction topology requires the corresponding manifest signature.

## Optional fused selective scan on CUDA

When creating a Stage 2 model, `--device cuda` defaults to the fused selective
scan from `mamba_ssm`, and `--device cpu` selects the PyTorch `parallel` scan.
Use `--scan-backend parallel` for the PyTorch implementation on CUDA.
On Linux with CUDA-enabled PyTorch and a matching CUDA toolkit, install
the optional Mamba backend from this example directory.

```bash
python -m pip install --no-build-isolation -r requirements-mamba.txt
python displacement/scan_backend.py
```

The check accepts `--width`, `--state-dim` and `--frames` to match a target
model and time grid. The training and evaluation commands bind the kernel
to the requested blocks automatically.
Both the run configuration and checkpoint record the effective scan backend.
Resuming Stage 2 and starting Stage 3 restore the checkpoint backend. A
conflicting Stage 2 `--scan-backend` on resume raises an error. To compare
the CUDA kernel's output and gradients with the PyTorch reference, run
`python -m pytest -q --confcutdir=. tests/test_temporal_recipe.py -k cuda_selective_scan`
in the same environment.
To run an exported fused model, call
`displacement.scan_backend.configure_scan_backend(model)` after loading its
`.mdlus` file. Binding is per instance and adds no parameters or buffers.
Historical checkpoints keep the same tensor layout. For execution without
the extension, construct the temporal model with the saved architecture and
`scan_backend="parallel"`, and load the same state dictionary strictly.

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
torchrun --standalone --nproc-per-node="${NUM_GPUS:-gpu}" train_stage_1.py \
    --preset circular-assembly-supervised \
    --manifest "$MANIFEST" --circular-assembly-groups "$ASSEMBLY_GROUPS" \
    --val-patch-ids-file "$PANEL" --output "$OUTPUT"
```

Resume a run with its original source revision, configuration and process count,
adding `--resume "$OUTPUT/last.pt"` to the command. The trainer checks a source
signature, so use a fresh output directory when switching to this revision.
The `circular-assembly-supervised` preset uses 500 epochs, 256 optimizer steps
per epoch, 16 requested regions per rank, BF16 training and an initial
learning rate of 0.0003.
The spatial model uses three mesh message-passing layers, one four-head
region exchange layer and four decoder residual blocks. The training loss
includes reconstructed fields, a next-latent term weighted by 0.1 and a
decoded one-step term weighted by 0.02. Node-count and material weighting use
exponent 1. With probability 0.4 a training draw requests all available patches
of one eligible circular assembly. Interior and interface edges carry weights
0.2 and 0.1 for the error in the displacement difference between their endpoints.
Deformation present in the target is part of the supervision.
The synthetic catalog groups the inner and outer shells of each annulus.
The two models are initialized together at the start of Stage 1.

On CUDA, Stage 1's `--prefetch-graphs` prepares the next sampled graph on
the CPU while the rank processes the current update. Each rank can have one
additional graph in flight. Use `--no-prefetch-graphs` for synchronous loading.
With spatial FE supervision enabled, the prefetch worker also reuses fixed
reference edge directions and lengths (up to 40 MiB per rank). Induced
stencils and valid labels still follow the selected graph and frame.
Within each optimizer step, the decoder reuses spatial embeddings, queries
and coordinate biases for targets with the same graph. They remain attached
to autograd until that step's backward pass. The temporal objective decodes
target frames in chunks from a shared decoder context.

```python
context = ae.prepare_decoder_context(batch)
reconstruction = ae(batch, decoder_context=context)["prediction"]
forecast = ae.decode_frames(
    batch, predicted_latents, frame_batch_size=4, context=context
)
```

`predicted_latents` has shape `[frames, context_patches, latent_dim]`.
Create a new context after changing the graph, weights, device or precision.
Stage 1 accumulates detached logging metrics on the device and transfers
them at reporting intervals. The per-step nonfinite-loss check remains active.

Existing commands can still use the `wheel-supervised` preset and the
`--wheel-groups`, `--wheel-batch-fraction`, `--wheel-edge-weight`,
`--wheel-interface-weight` and `--wheel-selection-weight` aliases. Existing
`wheel_shell_groups_v1` NPZ files retain their tire/rim fields.

The training-time scalar used for checkpoint selection combines normalized
reconstruction error and the optional circular-assembly metric. Use
`evaluate_components.py` to measure one-step prediction accuracy directly.

Run Stage 2 and Stage 3 in sequence after the preceding stage has produced
its final validation-selected checkpoint. Here `OUTPUT` is the Stage 1 run,
and the next two runs have their own output directories. The 900 and 200
epochs illustrate a full training schedule. Set budgets for your dataset.

```bash
torchrun --standalone --nproc-per-node="${NUM_GPUS:-gpu}" train_stage_2.py \
    --manifest "$MANIFEST" --initial-checkpoint "$OUTPUT/best.pt" \
    --output runs/stage2 --device cuda --epochs 900 --spatial-layers 2 \
    --temporal-layers 2 --region-attention-heads 4 --region-attention-width 64 \
    --dynamic-region-exchange --circular-assembly-groups "$ASSEMBLY_GROUPS" \
    --circular-assembly-sampling-prob 0.4 \
    --circular-assembly-edge-weight 0.2 --circular-assembly-interface-weight 0.1
torchrun --standalone --nproc-per-node="${NUM_GPUS:-gpu}" train_stage_3.py \
    --manifest "$MANIFEST" --initial-checkpoint runs/stage2/best.pt \
    --output runs/stage3 --device cuda --epochs 200 --unfreeze decoder \
    --circular-assembly-groups "$ASSEMBLY_GROUPS" \
    --circular-assembly-sampling-prob 0.4 \
    --circular-assembly-edge-weight 0.2 --circular-assembly-interface-weight 0.1
```

Optional seam supervision matches the predicted displacement difference
across a physical edge to the simulated difference. Gradient supervision
accounts for the reference edge length. Use `--seam-weight` for the
displacement difference and `--seam-gradient-weight` for the gradient,
and supply separate circular-assembly and seam sampling probabilities.
The loss applies to active shell edges crossing partitions within the same
physical shell region.
For a different mesh, build its own catalog before passing `--seam-edges`.

```bash
python -m displacement.temporal_seams --mesh mesh.npz \
    --mapping shell_topology.h5 --output seams.npz
```

## Optional concentric wheel partitions

`wheel_rings.py` takes one wheel's reference points, shell connectivity, and
the point clouds of the two bead rings. It fits the axle and assigns node and
cell bands by their perpendicular distance to that axle. The following command
uses millimeter coordinates and five internal boundaries. Boundaries are
configurable for other wheel geometries.

```bash
python wheel_rings.py --input wheel_reference.npz \
    --boundaries 90 150 208 250 285 --output wheel_bands.npz
```

The output contains one-based ring labels within that wheel. During mesh
preparation, assign each wheel unique geometric IDs, combine them with the
other mesh regions, and compact node IDs for use as training patches.
The recipe consumes the resulting prepared mesh and circular-assembly edge groups. The
synthetic generator provides a complete working example of the input files.
