# Multiscale Evolution of Regional Latents in Z-Space for Stable Long-Horizon Physical Prediction

Closes #{{ISSUE}}

## Description

This PR adds **MezSolver**, an experimental model for predicting time-dependent nodal displacements on large finite element meshes. It also adds mesh preprocessing utilities and a Toyota Yaris frontal impact example.

MezSolver encodes each region of the mesh as a latent state vector. Stacking these vectors at time `t` gives the regional state matrix `Z(t)`. The temporal model predicts a trajectory in this latent space (Z-space), and the decoder recovers the three displacement components at the requested nodes. In the vehicle example, the model predicts 30 frames from the reference mesh, the initial displacement field, and the impact speed.

### Model architecture

**Topology-guided regional encoding.** Mesh connectivity, part assignments, and local geometry guide the partition. Each node belongs to the core of exactly one region and may appear in neighboring regions as a halo node. The [spatial encoder](https://github.com/TSYG-Beijing/MezSolver-review/blob/08b4db30553e503a8c8c2db022bad7ac87ad1b9b/physicsnemo/experimental/models/MezSolver/spatial.py#L420-L506) passes messages along mesh edges. [Multiscale attention pooling](https://github.com/TSYG-Beijing/MezSolver-review/blob/08b4db30553e503a8c8c2db022bad7ac87ad1b9b/physicsnemo/experimental/models/MezSolver/layers.py#L324-L392) aggregates only core nodes, so overlapping neighborhoods preserve context without double-counting nodes during pooling. A region graph connects adjacent regions.

**Auxiliary one-step prediction.** During training, the encoder processes three consecutive frames. Given the first two latent states and the time increments between frames, the auxiliary predictor estimates the third state. The [training objective](https://github.com/TSYG-Beijing/MezSolver-review/blob/08b4db30553e503a8c8c2db022bad7ac87ad1b9b/examples/vehicle_crash/training/mezsolver_training/spatial_objective.py#L226-L283) penalizes errors in both the predicted latent state and the decoded nodal displacement field. Gradients flow through the prediction and decoding paths. The target latent state is detached.

**Load-conditioned temporal dynamics.** The [temporal predictor](https://github.com/TSYG-Beijing/MezSolver-review/blob/08b4db30553e503a8c8c2db022bad7ac87ad1b9b/physicsnemo/experimental/models/MezSolver/temporal.py#L528-L584) combines the initial latent states, static regional features, loading conditions, and time encodings. Mamba-style selective state-space blocks perform a causal scan over time. The state updates use the actual time increments, so the model can process nonuniform time grids. In the vehicle configuration, neighboring regions also exchange features at each time step after the first temporal block.

**Coordinate-conditioned decoding.** The [decoder](https://github.com/TSYG-Beijing/MezSolver-review/blob/08b4db30553e503a8c8c2db022bad7ac87ad1b9b/physicsnemo/experimental/models/MezSolver/spatial.py#L642-L679) combines Fourier features of local node coordinates with static features. The regional state and context modulate decoder activations through feature-wise linear modulation (FiLM). The vehicle model shares an encoder across parts and [routes nodes to decoder heads by part group](https://github.com/TSYG-Beijing/MezSolver-review/blob/08b4db30553e503a8c8c2db022bad7ac87ad1b9b/examples/vehicle_crash/training/engine/part_decoder.py#L285-L316).

### Model API

The public entry point is [`physicsnemo.experimental.models.MezSolver.model`](https://github.com/TSYG-Beijing/MezSolver-review/blob/08b4db30553e503a8c8c2db022bad7ac87ad1b9b/physicsnemo/experimental/models/MezSolver/model.py). Callers supply the partition, part assignments, and node ordering. The core model and its tests run independently of the vehicle example.

| Interface | Inputs and outputs |
| --- | --- |
| `PartitionAutoencoder.encode(batch)` | Maps nodal displacements of shape `(V, 3)` and graph features to regional states of shape `(P, L)`. Use `PartAutoencoder` for part-specific decoding. |
| `OneStepPredictor` | Predicts the next regional state from two consecutive states and their associated time increments. It provides auxiliary supervision in stage 1. |
| `TemporalPredictor` | Predicts a trajectory of shape `(T, P, L)` from the initial state on a strictly increasing time grid starting at zero. |
| `decode_frames()` | Returns displacements of shape `(T, D, 3)` in the requested node order. The `predict_trajectory()` helper preserves the observed displacement at time zero. |
| `DynamicsCorrectionNetwork` | Refines displacements using local geometry and prescribed contact pairs. The approximation assumes fixed pairs and reference normals and does not capture arbitrary sliding contact. |

Here, `V` counts local nodes including halo nodes, `P` counts regions, and `L` is the latent dimension per region. `T` and `D` count query times and requested nodes, respectively.

`PartitionAutoencoder` and `TemporalPredictor` inherit from `physicsnemo.core.Module`. The implementation reuses `FCLayer`, `Mlp`, and `FourierPositionalEmbedding` from `physicsnemo.nn`. The checkpoint loader accepts legacy parameter names for linear layers. Regression tests check outputs and gradients after loading.

### Finite element mesh preprocessing

The [preprocessing module](https://github.com/TSYG-Beijing/MezSolver-review/blob/08b4db30553e503a8c8c2db022bad7ac87ad1b9b/physicsnemo/experimental/models/MezSolver/preprocessing/__init__.py) converts a mesh into model inputs.

1. Generate a candidate partition with `adaptive_partition()` using local mesh spacing and optional response weights. Skip this step if region labels are available.
2. Use `partition_mesh()` to assign each core node to one region, preserve designated regions, and keep selected parts intact. Use `assign_element_regions()` to map node labels to finite elements.
3. Build edges, face adjacency, shared-node constraints, and static features with `build_mesh_topology()`. Use `MeshTopology.save()` and `load_mesh_topology()` to write and validate `graph.npz` and `graph.json`.

By default, `nodal_stretch()` computes reference edge vectors and displacement differences in double precision so that a uniform translation cancels before the stretch calculation. The `formulation="legacy"` option reproduces the arithmetic used for earlier candidate partitions. Small numerical changes can alter graph cuts, so exact reproduction requires checking the final node assignments.

### Vehicle example and training

The fixed mesh has 1,488,757 nodes. The [data manifest](https://github.com/TSYG-Beijing/MezSolver-review/blob/08b4db30553e503a8c8c2db022bad7ac87ad1b9b/examples/vehicle_crash/vehicle_partition/manifest.json) assigns entire trajectories to training (92), validation (12), and testing (12). Checkpoint selection uses the validation set. The forecast covers 5 to 150 ms at 5 ms intervals. The only observed response at inference time is the displacement field at time zero.

The reference partition contains 5,009 vehicle regions and 46 barrier regions. Starting from the verified 5,663-region parent partition, we merged the subregions of 288 cabin parts so that each part occupied one region. The [reconstruction checks](https://github.com/TSYG-Beijing/MezSolver-review/blob/08b4db30553e503a8c8c2db022bad7ac87ad1b9b/examples/vehicle_crash/reference/partition_replay.json) matched the reference node assignments, element labels, and file hashes for the resulting 5,055-region mesh. The launcher can download and verify missing graph files or use a local directory offline.

Each region has 128 base channels and 128 additional channels for local detail in large regions. The [temporal loss](https://github.com/TSYG-Beijing/MezSolver-review/blob/08b4db30553e503a8c8c2db022bad7ac87ad1b9b/examples/vehicle_crash/training/train_stage_2.py#L463-L480) evaluates these channel groups separately. The spatial model maps 918 part labels to 36 decoder heads. The [temporal configuration](https://github.com/TSYG-Beijing/MezSolver-review/blob/08b4db30553e503a8c8c2db022bad7ac87ad1b9b/examples/vehicle_crash/training/config/stage_2.yaml#L29-L41) uses two regional graph layers and four temporal state-space blocks, with impact speed and reference geometry as conditioning inputs.

Run `examples/vehicle_crash/training/run_all.py` to train all three stages from random initialization. Each stage also has a Python entry point.

| Stage | Entry point and configuration | Default training schedule |
| --- | --- | --- |
| 1. Spatial representation | [`train_stage_1.py`](https://github.com/TSYG-Beijing/MezSolver-review/blob/08b4db30553e503a8c8c2db022bad7ac87ad1b9b/examples/vehicle_crash/training/train_stage_1.py) · [`stage_1.yaml`](https://github.com/TSYG-Beijing/MezSolver-review/blob/08b4db30553e503a8c8c2db022bad7ac87ad1b9b/examples/vehicle_crash/training/config/stage_1.yaml) | Train the autoencoder with reconstruction and auxiliary one-step losses for 120 epochs of 32 optimizer updates each. |
| 2. Temporal evolution | [`train_stage_2.py`](https://github.com/TSYG-Beijing/MezSolver-review/blob/08b4db30553e503a8c8c2db022bad7ac87ad1b9b/examples/vehicle_crash/training/train_stage_2.py) · [`stage_2.yaml`](https://github.com/TSYG-Beijing/MezSolver-review/blob/08b4db30553e503a8c8c2db022bad7ac87ad1b9b/examples/vehicle_crash/training/config/stage_2.yaml) | Freeze the selected spatial model and cache the training trajectories in latent space. Optimize the temporal predictor for 10,000 updates using latent errors and displacement errors at sampled nodes. |
| 3. Residual and geometric corrections | [`train_stage_3.py`](https://github.com/TSYG-Beijing/MezSolver-review/blob/08b4db30553e503a8c8c2db022bad7ac87ad1b9b/examples/vehicle_crash/training/train_stage_3.py) · [`stage_3.yaml`](https://github.com/TSYG-Beijing/MezSolver-review/blob/08b4db30553e503a8c8c2db022bad7ac87ad1b9b/examples/vehicle_crash/training/config/stage_3.yaml) | Train three residual branches. Freeze their temporal modules and jointly fine-tune the spatial decoders for six epochs. Train the geometry correction network for 20 epochs. |

At [inference](https://github.com/TSYG-Beijing/MezSolver-review/blob/08b4db30553e503a8c8c2db022bad7ac87ad1b9b/examples/vehicle_crash/training/engine/predict_release.py#L114-L131), the model averages the three branch predictions in the solver's node order and applies the geometric correction.

Stages 1 and 2 default to a global batch size of `max(8, number of GPUs)` per optimizer update. With two GPUs, each worker accumulates gradients over four microsteps. Stage 3 distributes each branch's eight logical shards across the selected GPUs. The launcher saves the source files, configuration, and checksums needed to resume training.

[Model API](https://github.com/TSYG-Beijing/MezSolver-review/blob/08b4db30553e503a8c8c2db022bad7ac87ad1b9b/docs/api/models/MezSolver.rst) · [Vehicle example](https://github.com/TSYG-Beijing/MezSolver-review/blob/08b4db30553e503a8c8c2db022bad7ac87ad1b9b/examples/vehicle_crash/README.md) · [Training and checkpoint recovery](https://github.com/TSYG-Beijing/MezSolver-review/blob/08b4db30553e503a8c8c2db022bad7ac87ad1b9b/examples/vehicle_crash/training/README.md)

### Tests and validation

On Windows x64 with Python 3.12.15 and PyTorch 2.13.0+cpu, **537 tests and 130 subtests passed**. One fused scan test was skipped because it requires CUDA.

| Scope | Coverage | Result |
| --- | --- | --- |
| Core model and preprocessing | Nonuniform time grids, node ordering, pooling, masks, gradients, legacy checkpoints, and graph serialization. These tests ran in a source tree without `examples/`. | 262 passed |
| Vehicle example | Partitioning, configuration, training utilities, checkpoint recovery, inference, and verification of archived metrics | 275 passed, 130 subtests passed, 1 skipped |

The core model achieved 95% statement coverage. All seven pre-commit checks passed, as did dependency and lockfile checks, the wheel build, and a strict Sphinx build of the model API page.

Run the following commands from the repository root to test the model, validate the example configuration, and preview a two-GPU launch. These checks require neither the pretrained weights nor the training trajectories.

```bash
V=examples/vehicle_crash
uv sync --frozen --group dev
uv run --no-sync python -m pytest -q test/experimental/models/MezSolver
uv pip install -r "$V/requirements.txt"
uv run --no-sync python -m pytest -q "$V"
uv run --no-sync python "$V/training/run_all.py" check
uv run --no-sync python "$V/training/run_all.py" --dry-run --num-gpus 2
```

We checked launch commands for one, two, and three GPUs and ran an independent two-GPU dry run for each stage. These dry runs check how the launcher constructs commands. We have yet to measure memory use during a full two-GPU training run, test the fused scan on Linux with CUDA, or build the optional PyMetis extension.

The broader upstream `test/` run stopped at the failure threshold after 1,456 tests passed. All eight failures also occurred on the unmodified baseline `f894513`. Seven involved a missing MSVC compiler and one involved a floating-point assertion for mesh face area. Two additional tests encountered temporary-file cleanup errors on Windows. Both tests passed when rerun individually on the baseline and on this branch.

### Optional verification with released checkpoints

The [v3 inference bundle](https://github.com/TSYG-Beijing/MezSolver-review/releases/tag/MezSolver_carcrash_test-v3) is approximately 1.11 GB. It contains five checkpoint files, partition assets, the static graph, the initial state for a 46.7 km/h impact, and archived evaluation records.

```bash
I=examples/vehicle_crash/inference
B=MezSolver_carcrash_test
python "$I/download_assets.py" --output "$B"
```

Use the bundle's `ENVIRONMENT.md` to set up a separate inference environment. Activate it and run the following commands from the same repository root.

```bash
I=examples/vehicle_crash/inference
B=MezSolver_carcrash_test
python "$I/verify_release.py" --bundle "$B" --model "$B/model" --benchmark "$B/benchmark"
python "$I/inference.py" --bundle "$B" --bundled-model --device cpu --check
```

We verified 103 files and 360 archived frames and loaded all three prediction branches on the CPU. The `--bundled-model` flag selects the model code shipped with the release. The `--check` flag validates loading and inputs without generating a forecast. To generate a trajectory, replace `--check` with `--threads 4 --out prediction.npz` and choose an unused output path. Verifying the bundle alone does not establish numerical agreement with the development branch.

### Archived results for the Toyota Yaris example

The [archived evaluation](https://github.com/TSYG-Beijing/MezSolver-review/blob/08b4db30553e503a8c8c2db022bad7ac87ad1b9b/examples/vehicle_crash/MezSolver_carcrash_test.json) covers 12 held-out trajectories, 360 predicted frames, and 535,915,751 valid node–frame pairs. It excludes the initial frame and stationary barrier nodes and applies a node validity mask at each frame.

| Quantity | RMSE | Mean relative L2 error |
| --- | ---: | ---: |
| Displacement magnitude | 2.6050 mm | 0.4649% |
| 3D nodal position | 3.9478 mm | 0.1536% |

For displacement magnitude, the error at each node is the difference between the predicted and reference displacement magnitudes. For 3D position, it is the Euclidean distance between the predicted and reference positions. The [evaluation code](https://github.com/TSYG-Beijing/MezSolver-review/blob/08b4db30553e503a8c8c2db022bad7ac87ad1b9b/examples/vehicle_crash/inference/verify_release.py#L198-L220) pools squared errors over all valid node–frame pairs before taking the square root of the mean. For each frame, it divides the L2 norm of the error by the L2 norm of the corresponding reference field, then averages these ratios across frames. For the position metric, the reference field consists of the initial nodal coordinates plus the reference displacements.

These figures come from the original checkpoint evaluation. The [conversion record](https://github.com/TSYG-Beijing/MezSolver-review/blob/08b4db30553e503a8c8c2db022bad7ac87ad1b9b/examples/vehicle_crash/reference/conversion.json) confirms that all 3,433 tensor storage blocks remained identical when the part labels were translated into English. We have not retrained the full model or regenerated all 12 trajectories with this revision.

The [evaluation protocol](https://github.com/TSYG-Beijing/MezSolver-review/blob/08b4db30553e503a8c8c2db022bad7ac87ad1b9b/docs/benchmarks/yaris-1214/README.en.md#L374-L376) documents reuse of the holdout set during development. Test speeds range from 40.2 to 59.8 km/h, each within 0.2 km/h of a training speed. These results measure interpolation in impact speed on one fixed mesh over 150 ms. Generalization to other vehicles, meshes, speeds outside the training range, or longer prediction horizons remains untested.

## Checklist

- [ ] I am familiar with the [Contributing Guidelines](https://github.com/NVIDIA/physicsnemo/blob/main/CONTRIBUTING.md).
- [x] Tests cover the core model, mesh preprocessing, and the vehicle example.
- [x] The model API documentation, example index, and training and inference guides reflect these changes.
- [x] `CHANGELOG.md` includes entries for the model, preprocessing utilities, and vehicle example.
- [ ] An open issue is linked to this pull request.
- [ ] I have verified compliance with the [model implementation coding standards](https://github.com/NVIDIA/physicsnemo/blob/main/CODING_STANDARDS/MODELS_IMPLEMENTATION.md).

## Dependencies

The default tree partitioner uses NumPy. The default parallel scan uses PyTorch. This PR adds two optional extras in `pyproject.toml` and records them in `uv.lock`.

| Extra | When to install it |
| --- | --- |
| `mezsolver-metis` | Install `pymetis>=2025.2.2` for weighted graph partitioning with METIS. Loading an existing partition does not require PyMetis. |
| `mezsolver-mamba` | Install `mamba-ssm>=2.2.6.post3,<3` for the fused selective scan on Linux with CUDA. The `uv` build uses the same PyTorch version as the runtime. |

The lockfile adds eight package records relative to `f894513` and preserves all previously locked package versions. Both `uv sync --frozen` and the dependency consistency checks passed.

The example lists base dependencies in `requirements.txt`, optional METIS support in `requirements-metis.txt`, and the fused scan extension required for full vehicle training in `requirements-mamba.txt`.

### Training resources and external data

- Full training requires Linux, CUDA-enabled PyTorch, NCCL, a compatible Mamba extension, and more than 243 GiB of fast scratch storage. The reference run used eight NVIDIA H100 GPUs with 80 GB of memory each. The `--num-gpus` option takes precedence over `NUM_GPUS`. If neither is set, the launcher uses all visible GPUs. To check a two-GPU host, run `python examples/vehicle_crash/training/run_all.py preflight --num-gpus 2`.
- Users supply the HDF5 simulation trajectories, training masks, and element activity data for retraining. The training data, checkpoints, 13 partition assets, and static graph files are external to this PR.
- Reconstructing the reference partition from the base mesh requires the engineering adjustments stored in `regularized.npz`. Rebuilding the reference graph also requires complete surface or face adjacency data.

## Review Process

The PhysicsNeMo team reviews all pull requests before merging. GitHub may assign a maintainer based on the files changed. Automated reviews may include a confidence score. This score estimates merge readiness and does not determine acceptance. Please assess each suggestion on its merits and use the feedback controls to flag helpful or inaccurate comments.
