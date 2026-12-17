# Train MezSolver on vehicle impacts

[run_all.py](run_all.py) trains all three stages from random initialization.
It fits 92 trajectories, selects checkpoints on 12 validation trajectories
and reserves the 12 test trajectories for evaluation. The model predicts
three displacement components in millimetres every 5 ms through 150 ms.

## Start with Python

Run these commands from the repository root after following the
[installation instructions](../README.md#prepare-the-example). Both commands
work on CPU without vehicle data, weights or network access.

```bash
T=examples/vehicle_crash/training
python "$T/run_all.py" check
python "$T/run_all.py" --dry-run --num-gpus 2 --cache-workers 4
```

`check` validates the three configuration files and runs synthetic seam,
joint decoder and geometry checks. The dry run prints the commands for a
two-worker run. Each individual stage also accepts `--dry-run --num-gpus 2`.

## Prepare a training host

- Use one Linux host with CUDA PyTorch, NCCL and the compatible Mamba
  selective scan extension. Follow the
  [installation guide](../../../README.md#install-the-models).
  The [model API](../../../docs/api/models/MezSolver.rst) shows how the
  training code calls it.
- Verify the [vehicle partition](../README.md#prepare-the-example).
  Supply the original HDF5 histories, masks, element activity and dataset
  manifest separately. Keep `manifest.json` in the partition root and link
  its `training_hdf5` directory to the data if needed. Use `--partition`
  to select another copy of the reference partition.
- The launcher downloads missing [topology files](../README.md#static-topology)
  and verifies both SHA-256 digests. To use local files, pass
  `--topology-dir /absolute/path/to/topology --offline` with `graph.npz`
  and `graph.json` together in that directory.
- Allow more than 243 GiB of fast scratch storage, plus host RAM for
  caches. The reference run used eight 80 GB H100 GPUs.

### Vehicle data layout

The [manifest](../vehicle_partition/manifest.json) sets the solver node
order, case splits and normalization. Its `dataset_dir` points to
`training_hdf5/` under the selected partition. The
[HDF5 reader](mezsolver_training/data.py) and
[field cache](engine/field_cache.py) expect the following arrays.

| File | Required data |
| --- | --- |
| `cases/<case_id>.h5` | `node_ids` in mesh order and `time` in seconds. The first three channels of `fields` are U1, U2 and U3 in mm, with shape `[31, 1488757, 3]` after slicing. |
| `training_masks.h5` | `cases/<case_id>/valid_displacement_training` with shape `[31, 1488757]`. The rollout uses all finite frame-zero values as inputs. |
| `element_activity.h5` | `cases/<case_id>/shell/deleted_indptr` and `deleted_element_rows` identify the shell rows deleted at each frame. |

The initial frame supplies the observed displacement. The remaining 30
frames are prediction targets. Training and validation access only their
respective splits. See [Prepare the example](../README.md#prepare-the-example)
for the full list of files and external inputs.

## Check your GPUs

```bash
python "$T/run_all.py" preflight --num-gpus 2
```

This checks Mamba forward and backward passes and NCCL communication,
reports free GPU memory and estimates field cache sizes. It needs no
training data and creates no run. Peak memory also depends on activations
and latent tensors.

Set `--num-gpus` to any positive count up to the number of visible devices.
The default uses `NUM_GPUS` if set, then all visible GPUs. The launcher
respects `CUDA_VISIBLE_DEVICES`. Keep the scheduler's mask on managed hosts.

### Effective batch size

Stages 1 and 2 default to `max(8, number of GPUs)` samples per optimizer
update. Each active worker processes one graph or trajectory per microstep.
Two GPUs accumulate four microsteps. Three GPUs process 3 + 3 + 2 samples,
excluding padding from the loss. Use `--global-batch-size workers` for one
microstep or specify an integer at least as large as the worker count.

Stage 3 distributes each branch's eight logical shards among the selected
workers. Joint and geometry training split frames across workers. Changing
the GPU count can affect sampling, rounding and accuracy.

### Memory and precision

On two 48 GB GPUs, try `--checkpoint-encoder --cache-device cpu` on the
fresh run to recompute encoder activations and keep large caches in host
memory. This configuration still needs CUDA and additional host RAM.
An end-to-end vehicle run on two 48 GB GPUs remains unverified.

By default, cache placement depends on free GPU memory. Automatic precision
uses BF16 if every selected GPU supports it natively and FP32 otherwise.
Use `--precision fp32` to disable BF16 or `--precision bf16` to require it.

### CPU field cache

The [field cache](engine/field_cache.py) prepares displacement and validity
arrays for training and validation while Stage 1 runs. Use
`--cache-workers auto` (default) to use up to eight available CPUs or
`--cache-workers 4` to limit concurrent reads to four processes. This
setting is independent of `--num-gpus` and `--cache-device`. Reduce it
when host memory or shared storage bandwidth is limited.

## Launch a fresh run

Start one Python process outside `torchrun`. Choose two separate, unused
absolute directories. The launcher creates both and starts the workers.

```bash
OUT="$PWD/runs/vehicle-2gpu"
WORK=/scratch/vehicle-2gpu
python "$T/run_all.py" --num-gpus 2 --output-dir "$OUT" --work-dir "$WORK"
```

The explicit `run_all.py train` form runs the same workflow. Edit the YAML
files before starting. The run saves its settings and source hashes in
`logs/launcher.json` and `runtime/recipe.json`.

| Stage | Script and settings | Work performed |
| --- | --- | --- |
| 1 | [train_stage_1.py](train_stage_1.py) · [stage_1.yaml](config/stage_1.yaml) | Fit the spatial autoencoder for 120 epochs of 32 updates each. |
| 2 | [train_stage_2.py](train_stage_2.py) · [stage_2.yaml](config/stage_2.yaml) | Train the temporal Mamba predictor on latent trajectories for 10,000 updates. |
| 3 | [train_stage_3.py](train_stage_3.py) · [stage_3.yaml](config/stage_3.yaml) | Fit three residual branches, jointly refine the decoders for six epochs, train the geometry corrector for 20 epochs and verify the selected model. |

Stage 3 reads `residual.fullA`, `residual.fullB`, `residual.fullC`, `joint`
and `geometry` from the same file. Keep `geometry.objective.world` at
`auto` to follow the launcher. A fixed value must match the GPU count.

### Find the training code

The [training package](mezsolver_training/) contains the dataset reader,
configuration loader, spatial loss and GPU checks used by the three stages.
The launcher copies these files into `<output-dir>/mezsolver_training/`
and records their hashes. Workers use the saved copy. To resume an older
run, use its saved scripts and the installed model version recorded in
`runtime/recipe.json`.

| Operation | Implementation |
| --- | --- |
| Data and settings | [HDF5 reader](mezsolver_training/data.py), [CLI and YAML](mezsolver_training/config.py), [runtime verification](engine/recipe.py) |
| Stage 1 model and loss | [Grouped decoder and mesh routing](engine/part_decoder.py), [spatial objective](mezsolver_training/spatial_objective.py), [validation](engine/validation.py) |
| Stage 2 encoding and optimization | [Frozen encoder](engine/encode_backbone.py), [temporal model construction and training](train_stage_2.py) |
| Stage 3 prediction | [Initial-frame rollout](residual/cache_rollouts.py), [trajectory decoder](../../../physicsnemo/experimental/models/MezSolver/training/trajectory.py), [release evaluation](engine/predict_release.py) |
| Hardware and recovery | [Worker and memory settings](engine/execution.py), [step tracking](engine/pipeline.py), [source archive](engine/recipe.py) |

Stage 2 reads its optimizer settings and model dimensions from
`config/stage_2.yaml`. The preflight probe uses the same hidden and state
dimensions. The vehicle trainer computes the latent and panel losses in
`train_stage_2.py`. The residual cache and release evaluation predict the
30 future frames from the initial observation.

### Run one stage at a time

For a separate run, start stage 1 with fresh paths and the desired hardware
options. Wait for each command to finish. Stages 2 and 3 use the saved
settings and scratch directory from stage 1.

```bash
OUT="$PWD/runs/vehicle-staged"
WORK=/scratch/vehicle-staged
python "$T/train_stage_1.py" --num-gpus 2 --output-dir "$OUT" --work-dir "$WORK"
python "$T/train_stage_2.py" --output-dir "$OUT"
python "$T/train_stage_3.py" --output-dir "$OUT"
```

## Resume a run

After fixing an interruption, use the saved launcher in the original
output directory. Keep the original scratch directory, partition, GPU
count and environment. The launcher verifies the snapshot and skips
completed steps. Use the matching saved launcher for older runs.

```bash
python "$OUT/run_all.py" resume
```

## Monitor and verify

Inspect a running or completed snapshot from another terminal.

```bash
python "$T/run_all.py" progress --output-dir "$OUT"
```

The report reads the recorded GPU count, active or failed steps, current
loss and best validation score. It uses the run's own epoch and step counts.
The saved copy also supports `python "$OUT/run_all.py" progress`.

Follow `$OUT/logs/run.log` for progress and the individual step logs for
diagnostics. Stage 3 replays the 12 validation trajectories from frame
zero. After it finishes, check the selection metrics and release hashes.

```bash
cat "$OUT/result.json"
(cd "$OUT/release" && sha256sum -c SHA256SUMS)
```

Keep the complete `release/` directory, including `model.json`, the selected
weights, routing data, topology, source and `verification.json`. The
[reference inference example](../README.md#run-the-released-model) uses
the published weights and its matching inference bundle.
