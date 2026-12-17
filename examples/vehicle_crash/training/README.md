# Train MezSolver on vehicle impacts

[run_all.py](run_all.py) trains all three stages from random initialization.
It fits 92 trajectories, selects checkpoints on 12 validation trajectories
and reserves the 12 test trajectories for evaluation. The model predicts
three displacement components in millimetres every 5 ms through 150 ms.

For the published model and its single CPU sample, see
[Run the released model](../README.md#run-the-released-model).
To use a new run, see [Export a validation prediction](#export-a-validation-prediction).

## Start with Python

After [installing the checkout](../README.md#check-the-training-setup),
work from the repository root. Keep `T` set for the commands below.
These checks run on CPU without vehicle data, weights or network access.

```bash
T="$PWD/examples/vehicle_crash/training"
python "$T/run_all.py" check
python "$T/run_all.py" --dry-run --num-gpus 2 --cache-workers 4
```

`check` validates the three configuration files and runs synthetic seam,
joint decoder and geometry checks. The dry run prints the commands for a
two-worker run. Each individual stage also accepts `--dry-run --num-gpus 2`.

## Prepare a training host

- Use one Linux host with CUDA PyTorch, NCCL and the compatible Mamba
  selective scan extension. Follow the
  [model installation guide](../../../README.md#install-the-models).
  The [model API](../../../docs/api/models/MezSolver.rst) shows how the
  training code calls it.
- Verify the [vehicle partition](../README.md#prepare-the-example) in this checkout.
  Supply the original HDF5 histories, masks, element activity and dataset
  manifest separately. Keep `manifest.json` in the partition root and link
  its `training_hdf5` directory to the data if needed. Use `--partition`
  to select another copy of the reference partition. The bundled sample
  has a single initial state and cannot supply the simulation histories.
- The launcher downloads missing [topology files](../README.md#static-topology)
  and verifies both SHA-256 digests. To use local files, pass
  `--topology-dir /absolute/path/to/topology --offline` with `graph.npz`
  and `graph.json` together in that directory.
- Allow more than 243 GiB of fast scratch storage, plus space for
  results and host RAM for caches. Check your filesystem quota as well
  as free space. A RAM-backed work directory such as `/dev/shm` consumes
  host memory and can disappear on reboot.

### Vehicle data layout

The [manifest](../vehicle_partition/manifest.json) sets the solver node
order, case splits and normalization. Set `--partition` to the directory
containing `manifest.json`. The default layout is shown below.

```text
examples/vehicle_crash/vehicle_partition/
    manifest.json
    checksums.json
    assets/                      13 verified partition files
    training_hdf5/               external simulations
        dataset_manifest.json
        Toyota_yaris_116_front_v4.h5
        training_masks.h5
        element_activity.h5
        cases/<case_id>.h5
```

The full dataset has 116 case files. Before a fresh run, the launcher
checks that 92 training and 12 validation case files exist and contain
data. The reader checks the SHA-256 digests listed in `dataset_files`. The
[HDF5 reader](mezsolver_training/data.py) and
[field cache](engine/field_cache.py) expect the following arrays.

| File | Required data |
| --- | --- |
| `cases/<case_id>.h5` | `node_ids` in mesh order and `time` in seconds. The first three channels of `fields` are U1, U2 and U3 in mm, with shape `[31, 1488757, 3]` after slicing. |
| `training_masks.h5` | `cases/<case_id>/valid_displacement_training` with shape `[31, 1488757]`. The rollout uses all finite frame-zero values as inputs. |
| `element_activity.h5` | `cases/<case_id>/shell/deleted_indptr` and `deleted_element_rows` identify the shell rows deleted at each frame. |

The initial frame supplies the observed displacement. The remaining 30
frames are prediction targets. Training and model selection leave all
test trajectories out. The example checks mesh identity, node order,
time grid and split membership. To work with another mesh, start with the
[preprocessing API](../../../docs/api/models/MezSolver.rst#partition-a-finite-element-mesh).

## Check your GPUs

```bash
python "$T/run_all.py" preflight --num-gpus 2
```

Look for a successful Mamba forward and backward pass on every GPU and
`Passed NCCL all-reduce on 2 worker(s).` for this two-GPU example.
The probe needs no training data and creates no run. It reports free GPU
memory and field cache estimates. Activations and joint latent tensors
require additional memory.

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

The reference host used eight 80 GB H100 GPUs. The worker count and
cache settings can be changed for other machines. For two 48 GB GPUs,
start with `--checkpoint-encoder --cache-device cpu`. This recomputes
encoder activations in stage 1 and keeps large field caches on the host
in stage 3. A full run on physical 48 GB cards remains unverified.

| Setting | When to use it |
| --- | --- |
| `--cache-device auto` | Let each worker check free device memory before allocating a cache. |
| `--cache-device cpu` | Trade additional host memory and transfers for GPU space. CUDA is still required. |
| `--checkpoint-encoder` | Reduce spatial training memory by spending more time in backward passes. |
| `--precision auto` | Use BF16 where supported by all GPUs and FP32 otherwise. Select `bf16` or `fp32` explicitly to enforce one mode. |

With two workers the [preflight estimate](engine/execution.py) for each
worker is 47.8 GiB for joint training fields and 70.8 GiB for geometry
training fields. These are separate phases. Cache size estimates describe
the field arrays only. Measure actual device and host use during a run.

### CPU field cache

The [field cache](engine/field_cache.py) prepares displacement and validity
arrays for training and validation while stage 1 runs. The arrays
occupy about 58.1 GiB under `$WORK/arrays`. Use
`--cache-workers auto` (default) to use up to eight available CPUs or
`--cache-workers 4` to limit concurrent reads to four processes. This
setting is independent of `--num-gpus` and `--cache-device`. Reduce it
when host memory or shared storage bandwidth is limited.

The stage 1 [preset](mezsolver_training/spatial_config.py) also caches
HDF5 reads in each training process, with limits of 64 GiB for training
and 8 GiB for validation. To lower these limits, set `response_cache_mb`
and `validation_cache_mb` in [stage_1.yaml](config/stage_1.yaml) before
launch. The values are in MiB. Smaller caches can increase HDF5 reads.

## Launch a fresh run

Start one Python process outside `torchrun`. Choose two separate, unused
absolute directories. The launcher creates both and starts the workers.
Use a persistent volume for `OUT` and keep `WORK` available between stages.
The following example uses the local partition and fetches any missing
graph files. See [Launch](../README.md#launch) for an offline run.

```bash
OUT="$PWD/runs/vehicle-2gpu"
WORK=/scratch/vehicle-2gpu
python "$T/run_all.py" --num-gpus 2 --global-batch-size 8 \
    --checkpoint-encoder --cache-device cpu --cache-workers 2 \
    --output-dir "$OUT" --work-dir "$WORK"
```

The explicit `run_all.py train` form runs the same workflow. Edit the YAML
files before starting. The run saves its settings and source hashes in
`logs/launcher.json` and `runtime/recipe.json`. For comparisons, keep
these records along with the Git revision, PyTorch and CUDA versions,
GPU model and the output of `python -m pip freeze`.

| Stage | Script and settings | Work performed |
| --- | --- | --- |
| 1 | [train_stage_1.py](train_stage_1.py) · [stage_1.yaml](config/stage_1.yaml) | Fit the spatial autoencoder for 120 epochs of 32 updates each. |
| 2 | [train_stage_2.py](train_stage_2.py) · [stage_2.yaml](config/stage_2.yaml) | Train the temporal Mamba predictor on latent trajectories for 10,000 updates. |
| 3 | [train_stage_3.py](train_stage_3.py) · [stage_3.yaml](config/stage_3.yaml) | Fit three residual branches, jointly refine the decoders for up to six epochs, train the geometry corrector for 20 epochs and verify the selected model. |

Stage 3 reads `residual.fullA`, `residual.fullB`, `residual.fullC`, `joint`
and `geometry` from the same file. Keep `geometry.objective.world` at
`auto` to follow the launcher. A fixed value must match the GPU count.

The default joint fine-tuning budget is 36,000 seconds (10 hours).
If the trainer reaches this limit during an epoch, it still validates
the partial epoch before selecting a checkpoint. To compare runs, check
`epochs_completed`, `trained_steps` and `stopped_by_time` in
`$OUT/artifacts/joint/summary.json` alongside `joint.training.max_seconds`.

### Checkpoint selection

All three stages use validation data for selection. Their scores have
different definitions and cannot be compared across stages.

| Stage | Selection rule | Saved under `$OUT` |
| --- | --- | --- |
| 1 | Minimize the average of normalized reconstruction and one-step errors plus the weighted wheel node and interface errors. | `artifacts/spatial/best.pt` |
| 2 | Freeze the selected spatial model. Minimize `panel_rmse_mm + 0.6 * panel_relative_pct` on sampled nodes. Only frame zero enters the validation encoder. | `artifacts/trajectory/best.pt` |
| 3 | Rank eligible ensembles by normalized nodal and geometric error. Include the geometry correction only if it passes the [validation criteria](engine/export_release.py). | `release/model.json` and its referenced weights |

The first two stages save `history.jsonl` beside each checkpoint.
Stage 3 records the chosen ensemble and the `geometry_head` flag in
`result.json` under `selection`.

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
python "$T/train_stage_1.py" --num-gpus 2 --checkpoint-encoder --cache-device cpu \
    --output-dir "$OUT" --work-dir "$WORK"
python "$T/train_stage_2.py" --output-dir "$OUT"
python "$T/train_stage_3.py" --output-dir "$OUT"
```

## Resume a run

After fixing the cause of an interruption, use the saved launcher in the
original output directory. Keep the scratch directory, partition, GPU
count and installed model unchanged. The launcher verifies the saved
inputs, probes the GPUs again and continues through all remaining stages.
New runs store the SHA-256 digest of the external partition's
`manifest.json` in `logs/launcher.json`. Restore the original file before
resuming or starting a later stage. Even reformatting the JSON changes
this digest. Older snapshots retain their original checks. The manifest
check does not rehash every data or cache file.

```bash
python "$OUT/run_all.py" resume
```

Recovery operates at the level of **named steps**. A status of `0` in
`logs/<step>.status` marks a completed step. For interrupted `spatial`,
`dynamics` or `geometry` training, the launcher retains the partial
directory with an `.interrupted-<timestamp>` suffix and reruns that step
from its beginning. Allow space for both copies. To retry just stage 2 or
3, rerun the corresponding [stage command](#run-one-stage-at-a-time).

## Monitor and verify

From another terminal, set `OUT` to the absolute run path and use the
saved launcher. This command starts no training workers.

```bash
python "$OUT/run_all.py" progress
```

The report reads the recorded GPU count, active or failed steps, current
loss and best validation score. It uses the run's own epoch and step counts.
From the checkout, use `python "$T/run_all.py" progress --output-dir "$OUT"`.

Follow `$OUT/logs/run.log` for progress and the individual step logs for
diagnostics. Stage 3 replays the 12 validation trajectories from frame
zero. After it finishes, check the selection metrics and release hashes.

```bash
cat "$OUT/result.json"
(cd "$OUT/release" && sha256sum -c SHA256SUMS)
```

Look for `validated` set to `true` and `test_used` set to `false`.
The [validation replay](engine/predict_release.py) loads the selected
weights in a fresh process. It checks 360 frames with 535,913,281 valid
node–frame pairs, excluding the fixed barrier. The result fields are
**validation metrics** for this run.

| Field in `result.json` | Meaning |
| --- | --- |
| `rmse_mm` | Square root of the mean squared Euclidean displacement error over all valid node–frame pairs. This also equals 3D position RMSE on this fixed mesh. |
| `last_mm` | The same RMSE at 150 ms, pooled over validation trajectories. |
| `mean_frame_rel_pct` | Mean of per-frame displacement vector error norms divided by the reference displacement norms, in percent. |
| `release_sha` | SHA-256 digest of the selected `release/model.json`. |

Keep the complete `release/` directory, including weights, routing data,
topology, source and `verification.json`. The latter contains validation
results by time and by case.

Compare your validation results with the validation column of the
[v4 benchmark](../README.md#which-checkpoint-produced-the-benchmark).
The separate test column uses 12 different trajectories. The public
CSV files let you recompute both sets of v4 scores. Evaluating new
weights requires the corresponding simulation histories.

## Export a validation prediction

Use a CUDA GPU, the matching installation and the original run directory.
The saved [predictor](engine/predict_release.py) checks the model and
dataset identity. The commands below read the paths and first validation
case from the run records, then write a single 30-frame NPZ file.

```bash
(
    set -e
    cd "$OUT"
    WORK11=$(python -c \
        'import json; print(json.load(open("logs/launcher.json"))["work"])')
    VEHICLE_PARTITION=$(python -c \
        'import json; print(json.load(open("logs/launcher.json"))["partition"])')
    export WORK11 VEHICLE_PARTITION
    CASE=$(python -c \
        'import json; print(json.load(open("release/model.json"))["cases"][0])')
    python -B -m engine.predict_release --release release --predict-only \
        --case "$CASE" --out forecasts
)
```

Use a fresh output directory. Omit `--case "$CASE"` to write one NPZ for
each validation trajectory, about 6.5 GB total. This entry point accepts
validation cases only. Each forecast uses frame zero and the prescribed
speed. The public [sample command](../README.md#run-the-released-model)
uses a separate bundle with its own checkpoints and source hashes.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| `Missing training input` or `Dataset identity mismatch` | Check the [data layout](#vehicle-data-layout), the target of `training_hdf5` and the manifest digests. The public ZIP contains only the sample's initial state. |
| Missing or invalid `graph.npz` or `graph.json` | Run the [offline graph check](../README.md#prepare-the-example) on the pair. For a new run point `--topology-dir` at the verified directory. Restore the exact saved files for a restart. |
| Preflight fails | Check the GPU mask, CUDA PyTorch, NCCL and the Mamba build in the active environment. Repeat with `--precision fp32` if native BF16 is unavailable. |
| CUDA memory exhaustion | Check which step failed. For a new run, use [encoder checkpointing and host caches](#memory-and-precision) and budget for additional host RAM. |
| `No space left on device` or quota failure | Check scratch and output space, quotas and inodes. Preserve both directories while resolving the storage limit, then [resume](#resume-a-run). |
| Changed source, worker count or YAML | Restore the environment and files recorded by the run. Use new output and scratch directories when changing the training configuration. |
