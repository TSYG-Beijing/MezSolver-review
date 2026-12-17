# MezSolver vehicle crash example

MezSolver predicts the three components of nodal displacement for a Toyota
Yaris frontal impact. It uses the reference mesh, impact speed and frame-zero
state to forecast **30 frames from 5 to 150 ms**. The mesh contains
1,488,757 nodes in 5,055 regions. The fixed split has 92 training, 12
validation and 12 held-out test trajectories.

| Goal | Start here |
| --- | --- |
| Predict a sample with the five released checkpoints | [Run the released model](#run-the-released-model) · [Inference commands](inference/) |
| Verify or rebuild the mesh and graph | [Partition assets](vehicle_partition/README.md) · [Partition algorithm and figures](vehicle_partition/PARTITIONING.md) · [Static topology](#static-topology) |
| Train a new model from random weights | [Required inputs](#prepare-the-example) · [Launch](#launch) · [Training guide](training/README.md) |
| Trace the model and its training inputs | [Model API](../../docs/api/models/MezSolver.rst) · [Training code](training/README.md#find-the-training-code) · [Dataset layout](training/README.md#vehicle-data-layout) |

Run the commands below from the repository root. Use Python 3.11 or newer.

## Run the released model

[Download and extract](inference/download_assets.py) the [v3 release][release]
into a new directory. The downloader verifies the ZIP against the
[recorded SHA-256 digest](reference/MezSolver_carcrash.zip.sha256) before
extracting any files.

```text
python examples/vehicle_crash/inference/download_assets.py --output MezSolver_carcrash_test
```

For offline installation, download the [1.11 GB ZIP][zip] and its
[checksum][checksum] separately. Add `--archive /path/to/MezSolver_carcrash.zip`
to the command above. The downloader also recognizes four earlier archives
when supplied explicitly. Network downloads require the current v3 digest.

Use a separate environment for the versions in
`MezSolver_carcrash_test/ENVIRONMENT.md` so that installing the pinned
release preserves your editable development installation. The bundled example uses
the initial state at **46.7 km/h**. It runs on CPU without the training data.

```text
python examples/vehicle_crash/inference/verify_release.py \
    --bundle MezSolver_carcrash_test --model MezSolver_carcrash_test/model \
    --benchmark MezSolver_carcrash_test/benchmark
python examples/vehicle_crash/inference/inference.py \
    --bundle MezSolver_carcrash_test --bundled-model --device cpu --check
python examples/vehicle_crash/inference/inference.py \
    --bundle MezSolver_carcrash_test --bundled-model --device cpu --threads 4 --out prediction.npz
```

1. [Verify the release](inference/verify_release.py) checks 103 package files,
   including 69 model files, and recomputes seven metrics from archived
   frame records.
2. [Load the model](inference/inference.py) with `--check` to verify the
   backbone, three residual branches, geometry corrector and mesh bindings.
3. Use `--out` with a new filename for the forecast. The NPZ takes about
   542 MB. Its `displacement_mm` array has shape `(30, 1488757, 3)`. The node
   axis follows `node_ids` in solver order. The `times_s` array gives the
   prediction times in seconds.

Use `--device cuda` with the CUDA and Mamba dependencies listed in
`ENVIRONMENT.md`. The archive also includes `predict_validation.py` for
users with the full validation dataset. See the README inside the ZIP for
that workflow.

### Check the shared model and CPU prediction

With `--bundled-model`, the verified v3 snapshot takes precedence in the
forecast process only. The installed package remains unchanged. The loader
still checks all model source files byte for byte. Without this option, v3
uses a matching installation or its own copy when MezSolver is absent.
It rejects different installed sources.

The current checkout adds input checks to `layers.py`, `spatial.py` and
`temporal.py`. To compare the 11 original source files, extract them from
the matching revision in a full clone of MezSolver-review.

```bash
M=physicsnemo/experimental/models/MezSolver
revision=96febf5766b22f467288b834a20a48861cb4a228
mkdir ./v3-source
git archive "$revision" "$M" | tar -xf - -C ./v3-source
python examples/vehicle_crash/inference/verify_release.py \
    --bundle MezSolver_carcrash_test --compare-source "./v3-source/$M"
python examples/vehicle_crash/inference/verify_release.py --prediction prediction.npz
```

The last command checks the NPZ against the earlier CPU prediction, including
node order, times, speed and checkpoint identity. In the
[v3 CPU regression](reference/v3_parity.json), all 133,988,130 float32
displacement components matched exactly, with a maximum absolute difference
of 0 mm. This check covers one trajectory. Use the recorded environment and
four CPU threads for a bitwise comparison. Hardware, thread count and math
libraries can affect rounding.

A separate CPU replay loaded the same weights into the updated
`PartAutoencoder` and `TemporalPredictor` with strict state dictionaries.
The residual branches and geometry corrector used the original weights.
All 133,988,130 float32 displacement values matched the v3 baseline byte
for byte. The solver IDs, time vector, speed and model digest also matched.
This regression covers the 46.7 km/h sample and uses only its initial frame.

### Which checkpoint produced the benchmark?

The [reference metrics](MezSolver_carcrash_test.json) come from the
[original evaluation](reference/original.json) of 12 held-out trajectories
and 360 frames. Translating the labels of 918 parts across 36 groups changed
the metadata and dependent hashes. The [conversion record](reference/conversion.json)
and [paired CPU check](reference/parity.json) document the 3,433 matching
tensor storage blocks and the original sample comparison.

The v3 release preserves the five weight files and `model/model.json` from
the [first English release][legacy]. The `training_source` field in
`model/runtime.json` preserves the training source hashes. Its `source`
field identifies the files needed for inference.

To verify an independent local replay, run the command below with a directory
containing `comparison.json`, `frames.csv`, `overall.csv` and `per_speed.csv`.
It checks both model identities and the totals for all 12 test speeds on CPU.

```text
python examples/vehicle_crash/inference/verify_release.py --gpu-replay /absolute/path/to/replay
```

## Prepare the example

For full vehicle training, follow the [installation guide](../../docs/api/models/MezSolver.rst#install-mezsolver)
on a Linux host with CUDA GPUs, NCCL and a matching CUDA toolkit. Install
the [training dependencies](requirements.txt) and the
[Mamba extension](requirements-mamba.txt) in the same environment as PhysicsNeMo.

```text
python -m pip install -r examples/vehicle_crash/requirements.txt
python -m pip install --no-build-isolation -r examples/vehicle_crash/requirements-mamba.txt
```

This repository includes 13 [partition assets](vehicle_partition/README.md).
Fetch the two large mesh files with Git LFS if they are still pointers.
Verify the partition before training.

```bash
git lfs pull --include="examples/vehicle_crash/vehicle_partition/assets/*"
python examples/vehicle_crash/preprocessing/verify_partition.py
```

Alternatively, pass `--partition` to the launcher with the path to a
verified partition containing both the assets and the simulation data.

The [partition manifest](vehicle_partition/manifest.json) fixes the node
order, normalization and split. Provide the external simulation dataset
under `examples/vehicle_crash/vehicle_partition/training_hdf5/`, or link
that directory to the dataset. The complete dataset contains
`dataset_manifest.json`, `Toyota_yaris_116_front_v4.h5`, `training_masks.h5`,
`element_activity.h5` and `cases/<case_id>.h5` for each of the 116 cases.
Training and model selection use only the training and validation splits.
The [data layout](training/README.md#vehicle-data-layout) lists the required
arrays and their units. The inference ZIP includes just the sample's
initial state and validity mask.

## Static topology

The training launcher downloads missing graph files to
`examples/vehicle_crash/topology/` and verifies their hashes. To prepare the
graph separately, use the [topology downloader](preprocessing/download_topology.py).
The second command checks the local files without network access.

```text
python examples/vehicle_crash/preprocessing/download_topology.py
python examples/vehicle_crash/preprocessing/download_topology.py --offline
```

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| [graph.npz][npz] | 331,411,341 | `1c320fe7fd9d612a909bdc75a8e7433e76643dfcfa77c6606e24beb3036748ea` |
| [graph.json][meta] | 928 | `a3726eb23c4fb5b3522ffd39a855950f4c8a97c031ee60e73ae131631b2e6bc5` |

To reuse the extracted graph, add
`--topology-dir /absolute/path/to/MezSolver_carcrash_test/model/topology --offline`
to a fresh training command. Keep both files together. The downloader refuses
to overwrite an existing file with an unexpected digest.

The shared [patch sampler](../../physicsnemo/experimental/models/MezSolver/preprocessing/graph.py)
builds mini-batches from the partition.
The [joint decoder](training/joint/joint_topology.py) and
[geometry corrector](training/geometry/model_geo.py) use the reference
graph. It contains 1,488,757 nodes, 3,195,891 edges, 2,382,754 adjacent face
pairs, shared-node constraints, neighborhood weights and static features.

### Reconstruct the partition

Training and inference use the published 5,055-region mesh directly.
To [rebuild it](vehicle_partition/PARTITIONING.md#rebuild-the-training-mesh),
start with the verified parent mesh or the original base mesh and the
archived engineering-adjusted labels in `regularized.npz`. These inputs
are external. [build_partition.py](preprocessing/build_partition.py) checks
their hashes and reconstructs the region graph and optional encoder and
element fields. Pass the verified mesh to the topology builder with `--mesh`.

For a new mesh, use the automatic labels directly or
[adjust region boundaries](../../docs/api/models/MezSolver.rst#optional-engineering-adjustments)
before merging parts. Both paths use the same `partition_mesh` function.

### Regenerate the graph from local FE data

For a new mesh, use the [model preprocessing API](../../docs/api/models/MezSolver.rst#build-a-finite-element-graph-on-cpu).
For this vehicle, the [topology builder](preprocessing/build_topology.py)
uses the published [group IDs and feature scales](topology_config.json).
It requires the installed model, the public partition and one external input.

| Option | Local input |
| --- | --- |
| `--surface` | Complete shell and solid surface with `xyz`, `node_ids`, zero-based triangle rows `tri`, per-triangle `pid` and original `element_row` |
| `--faces` | Original adjacent-face archive with `quad`, `pid`, `xyz_sha` and `node_sha` |

The public partition includes only shell triangles. Use the
[verified graph pair](#static-topology) if neither source is available.
Otherwise, choose one command and a new output directory.

```text
python examples/vehicle_crash/preprocessing/build_topology.py \
    --surface /path/to/mesh.npz --output rebuilt
python examples/vehicle_crash/preprocessing/build_topology.py \
    --faces /path/to/faces12.npz --output cached
```

With `--surface`, the builder verifies node order, removes redundant skins
and pairs triangles across element boundaries. It compares the decompressed
hinge arrays to avoid platform-specific compression differences. With
`--faces`, it verifies the archive directly. Both paths check the two output
digests. The reference reconstruction from 2,678,184 surface triangles
reproduced all 14 graph arrays and both serialized files byte for byte.

## Launch

[Check the vehicle training setup](training/run_all.py) and preview the complete
schedule or any individual stage. These commands run on CPU without
downloading data or writing a training run.

```text
python examples/vehicle_crash/training/run_all.py check
python examples/vehicle_crash/training/run_all.py --num-gpus 2 --dry-run
python examples/vehicle_crash/training/train_stage_1.py --num-gpus 2 --dry-run
python examples/vehicle_crash/training/train_stage_2.py --num-gpus 2 --dry-run
python examples/vehicle_crash/training/train_stage_3.py --num-gpus 2 --dry-run
```

On the training host, verify the selective scan and NCCL communication
before launching a fit. The probe needs no vehicle data.

```text
python examples/vehicle_crash/training/run_all.py preflight --num-gpus 2
```

Start one Python process outside `torchrun`. The launcher uses one worker per
selected GPU. `--num-gpus` overrides `NUM_GPUS`. With neither set it uses all
visible GPUs. See the [GPU settings](training/README.md#check-your-gpus)
for batch accumulation,
precision, CPU caches and encoder checkpointing. The probe checks kernel
and communication support. Memory requirements depend on the training settings.

### Run all three stages

Choose two separate, unused absolute paths for results and scratch storage.
Start the launcher once. It initializes the model randomly and runs all
three stages in sequence. The `train` subcommand is optional.

```text
python examples/vehicle_crash/training/run_all.py --num-gpus 2 \
    --output-dir /absolute/runs/vehicle --work-dir /absolute/scratch/vehicle
```

### Run individual stages

For manual control, start a separate run with stage 1. Wait for each stage
to finish before starting the next one. Stages 2 and 3 use the saved settings
in the output directory to find checkpoints in the original work directory.

| Stage | Python entry point | Configuration |
| --- | --- | --- |
| Spatial autoencoder | [train_stage_1.py](training/train_stage_1.py) | [stage_1.yaml](training/config/stage_1.yaml) |
| Temporal evolution | [train_stage_2.py](training/train_stage_2.py) | [stage_2.yaml](training/config/stage_2.yaml) |
| Residual branches, joint fine-tuning and geometry correction | [train_stage_3.py](training/train_stage_3.py) | [stage_3.yaml](training/config/stage_3.yaml) |

```text
python examples/vehicle_crash/training/train_stage_1.py --num-gpus 2 \
    --output-dir /absolute/runs/staged --work-dir /absolute/scratch/staged
python examples/vehicle_crash/training/train_stage_2.py --output-dir /absolute/runs/staged
python examples/vehicle_crash/training/train_stage_3.py --output-dir /absolute/runs/staged
```

### Resume an interrupted run

Keep the original work directory, partition, worker count and environment.
Use the saved launcher in the output directory to resume the run.

```text
python /absolute/runs/vehicle/run_all.py resume
```

See the [training guide](training/README.md) for checkpoint selection,
recovery, logs and validation of a newly trained model. Each training run
records its own source hashes and results.

[zip]: https://github.com/TSYG-Beijing/MezSolver-review/releases/download/MezSolver_carcrash_test-v3/MezSolver_carcrash.zip
[release]: https://github.com/TSYG-Beijing/MezSolver-review/releases/tag/MezSolver_carcrash_test-v3
[legacy]: https://github.com/TSYG-Beijing/MezSolver-review/releases/tag/MezSolver_carcrash_test
[checksum]: https://github.com/TSYG-Beijing/MezSolver-review/releases/download/MezSolver_carcrash_test-v3/MezSolver_carcrash.zip.sha256
[npz]: https://github.com/TSYG-Beijing/MezSolver-review/releases/download/MezSolver_carcrash_test/graph.npz
[meta]: https://github.com/TSYG-Beijing/MezSolver-review/releases/download/MezSolver_carcrash_test/graph.json
