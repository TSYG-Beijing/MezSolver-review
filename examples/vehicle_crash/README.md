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

Use the [v4 eight-GPU reproduction][release] to predict **30 frames at
46.7 km/h** from the supplied initial state. The ZIP contains the five
checkpoints, the model source used for inference, the mesh and the topology.
It does not require training data, Git LFS or an editable MezSolver installation.

### Download and verify

Start from the repository root with a fresh Python 3.11+ environment and
a compatible PyTorch build. Choose a new directory for the 1.11 GB download.
The [installer](inference/download_assets.py) checks the [pinned SHA-256
digest](reference/MezSolver_carcrash.zip.sha256) before extracting the ZIP.
Downloading and checking the archive use only the Python standard library.

```bash
python examples/vehicle_crash/inference/download_assets.py --output MezSolver-v4
python examples/vehicle_crash/inference/verify_release.py --bundle MezSolver-v4 --model MezSolver-v4/model --benchmark docs/benchmarks/yaris-1214/metrics-v4
```

The [verifier](inference/verify_release.py) checks 127 package files,
including the model inventory and its 103 entries. It checks checkpoint
identities and the stored validation replay without loading PyTorch objects.
The benchmark option recomputes seven metrics on each split from the
[validation](../../docs/benchmarks/yaris-1214/metrics-v4/validation.csv) and
[test](../../docs/benchmarks/yaris-1214/metrics-v4/test.csv) tables. The
720 records live in the repository. The ZIP contains one initial state.

For offline use, download the [ZIP][zip] and [checksum][checksum] first.
Use this alternative to the first command, then run the same verifier.

```bash
python examples/vehicle_crash/inference/download_assets.py --archive MezSolver_carcrash.zip --output MezSolver-v4
```

### Load and run on CPU

```bash
python -m pip install nvidia-physicsnemo==2.2.2 numpy h5py jaxtyping packaging omegaconf
python examples/vehicle_crash/inference/inference.py --bundle MezSolver-v4 --device cpu --check
python examples/vehicle_crash/inference/inference.py --bundle MezSolver-v4 --device cpu --threads 4 --out prediction.npz
```

The [runner](inference/inference.py) checks the inventory before starting
`predict.py` in a fresh process. v4 automatically selects the verified
snapshot. The installed PhysicsNeMo package stays unchanged. The
`--check` command loads the networks and verifies their bindings to the
mesh. Use an unused filename for each prediction. The output needs about
542 MB and contains five arrays.

| Field | Meaning |
| --- | --- |
| `displacement_mm` | Float32 displacements in mm, shape `(30, 1488757, 3)`. |
| `node_ids` | Solver node ID for each row of the displacement field. |
| `times_s` | Query times in seconds, 0.005 through 0.150. |
| `speed_kmh` | Prescribed speed in km/h. |
| `release_sha` | SHA-256 of the exported `model/model.json`. |

For a standalone installation without this checkout, enter the extracted
directory and run `python -B predict.py --device cpu --check` or
`python -B predict.py --device cpu --threads 4 --out prediction.npz`.
Keep the entire extracted directory together.

### Run on a CUDA GPU

Use Linux with a compatible CUDA toolkit, CUDA-enabled PyTorch and the
[Mamba extension](requirements-mamba.txt). The reference host used PyTorch
2.13.0 with CUDA 13.0 and Mamba 2.2.6.post3. After the base installation,
run the following commands from the repository root.

```bash
python -m pip install --no-build-isolation -r examples/vehicle_crash/requirements-mamba.txt
python examples/vehicle_crash/inference/inference.py --bundle MezSolver-v4 --device cuda --check
python examples/vehicle_crash/inference/inference.py --bundle MezSolver-v4 --device cuda --out prediction-gpu.npz
```

The repository runner also accepts `--device auto`. It selects CUDA when
PyTorch detects CUDA and the Mamba package is present. Otherwise it uses
CPU. Choose `--device cpu` explicitly for the CPU reference.

### Check the shared model and CPU prediction

The first command compares all 30 packaged Python modules with this
checkout, including preprocessing and training. The next commands are
optional, strict regression checks for the corresponding CPU and CUDA
outputs. Run only the checks for files you have generated.

```bash
python examples/vehicle_crash/inference/verify_release.py --bundle MezSolver-v4 --compare-source physicsnemo/experimental/models/MezSolver
python examples/vehicle_crash/inference/verify_release.py --prediction prediction.npz
python examples/vehicle_crash/inference/verify_release.py --prediction prediction-gpu.npz --prediction-device cuda
```

[Reference hashes](reference/v4_parity.json) cover all 133,988,130
displacement components, node ordering, time grid, speed and model identity.
The CPU sample used Python 3.14.6, PyTorch 2.14.0, PhysicsNeMo 2.2.2,
NumPy 2.5.3 and four threads. Device, library and kernel differences can
change the last bits. The RMS distance between the CPU and CUDA results
was 0.002492 mm. A prediction hash compares one execution to a reference
execution. Measuring prediction error against finite element responses
requires the corresponding simulation data.

### Which checkpoint produced the benchmark?

The [v4 record](MezSolver_carcrash_test.json) identifies the frozen
`joint_qs3` ensemble retrained from random initialization on eight H100s.
The model uses `backbone.pt`, `fullAqs3.pt`, `fullBqs3.pt`, `fullCqs3.pt`
and `geometry.pt` together. Validation position RMSE was **4.2101 mm** and
test position RMSE was **3.9380 mm**. See the [reproduction report](../../docs/benchmarks/yaris-1214/reproduction-v4.md)
for the split, selection criteria, timings and limitations.

The [historical model comparison](../../docs/benchmarks/yaris-1214/README.en.md)
uses the [v3 reference](reference/v3.json). Its original [conversion
record](reference/conversion.json) and [CPU regression](reference/v3_parity.json)
remain available. For that comparison, select the archived release explicitly.

```bash
python examples/vehicle_crash/inference/verify_release.py --release v3 --benchmark docs/benchmarks/yaris-1214
```

To rerun the old sample, supply the [v3 ZIP](https://github.com/TSYG-Beijing/MezSolver-review/releases/tag/MezSolver_carcrash_test-v3)
via `--archive`, extract into a separate directory and pass `--bundled-model`
to `inference.py`. Use `--release v3` when checking the previous bundle,
model or prediction. The historical `--gpu-replay` check requires
`--release v3` and a directory containing `comparison.json`, `frames.csv`,
`overall.csv` and `per_speed.csv`. Network downloads always use v4.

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

[zip]: https://github.com/TSYG-Beijing/MezSolver-review/releases/download/MezSolver_carcrash_test-v4/MezSolver_carcrash.zip
[release]: https://github.com/TSYG-Beijing/MezSolver-review/releases/tag/MezSolver_carcrash_test-v4
[checksum]: https://github.com/TSYG-Beijing/MezSolver-review/releases/download/MezSolver_carcrash_test-v4/MezSolver_carcrash.zip.sha256
[npz]: https://github.com/TSYG-Beijing/MezSolver-review/releases/download/MezSolver_carcrash_test/graph.npz
[meta]: https://github.com/TSYG-Beijing/MezSolver-review/releases/download/MezSolver_carcrash_test/graph.json
