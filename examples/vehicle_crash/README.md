# MezSolver vehicle crash example

MezSolver predicts the three components of nodal displacement for a Toyota
Yaris frontal impact. It uses the reference mesh, impact speed and frame-zero
state to forecast **30 frames from 5 to 150 ms**. The mesh contains
1,488,757 nodes in 5,055 regions. The fixed split has 92 training, 12
validation and 12 held-out test trajectories.

| Goal | What you need | Start here |
| --- | --- | --- |
| Forecast the 46.7 km/h sample | CPU and the public [v4 bundle][release] | [Run the released model](#run-the-released-model) |
| Recompute published scores | Python standard library | [Validation and test metrics](#which-checkpoint-produced-the-benchmark) |
| Check the configuration and preview training | CPU and the source checkout | [Check the training setup](#check-the-training-setup) |
| Verify the 5,055 regions and graph | NumPy and the v4 bundle | [Partition assets](vehicle_partition/README.md) and [static topology](#static-topology) |
| Train from random weights | Linux, CUDA GPUs, partition assets, graph and external simulation histories | [Prepare the example](#prepare-the-example) and [launch](#launch) |
| Rebuild the mesh or graph | Additional finite element data | [Partition algorithm and figures](vehicle_partition/PARTITIONING.md) and [graph inputs](#regenerate-the-graph-from-local-fe-data) |

Run the commands from the repository root using Python 3.11–3.14.
Shell examples use Bash.
The Python entry points require no shell scripts. For the model calls and
tensor shapes, see the [API guide](../../docs/api/models/MezSolver.rst)
and the [training code map](training/README.md#find-the-training-code).

## Run the released model

The [v4 release][release] includes five checkpoints, the model source,
the mesh, the graph and one initial state at **46.7 km/h**. You can forecast
this validation trajectory without the training data. To check the published
scores without downloading the weights, go to the
[validation and test metrics](#which-checkpoint-produced-the-benchmark).

The [MezSolver review repository][review] hosts the external checkpoints
and sample assets. Check the applicable terms for the vehicle data and
weights before use or redistribution. The download checks verify file
integrity only. Full simulation histories are supplied separately.

### Download and verify the bundle

Choose a new extraction directory. The [downloader](inference/download_assets.py)
checks the ZIP against the [pinned digest](reference/MezSolver_carcrash.zip.sha256)
before extraction. Download and verification use only the Python standard
library.

```bash
I=examples/vehicle_crash/inference
B=MezSolver-v4
python "$I/download_assets.py" --output "$B"
python "$I/verify_release.py" --bundle "$B" --model "$B/model"
```

The [verifier](inference/verify_release.py) checks 127 package files, including
the model inventory and its 103 entries. It also checks the checkpoint
identities and the stored validation results without loading PyTorch objects.

For offline use, download the [1.11 GB ZIP][zip] and its [checksum][checksum]
in advance. Add `--archive /path/to/MezSolver_carcrash.zip` to the download
command above. Keep the extracted directory intact.

### Forecast on CPU

Use a separate environment with a compatible PyTorch build to preserve your
editable PhysicsNeMo installation. Run the following commands in the same
shell with `I` and `B` set as above.

```bash
python -m pip install nvidia-physicsnemo==2.2.2 numpy h5py jaxtyping packaging omegaconf
python "$I/inference.py" --bundle "$B" --device cpu --check
python "$I/inference.py" --bundle "$B" --device cpu --threads 4 --out prediction.npz
```

The [runner](inference/inference.py) verifies the package and starts `predict.py`
in a fresh process. It automatically loads the frozen v4 model. The `--check`
option loads the backbone, three residual branches and geometry corrector,
then checks their mesh bindings. Use `--out` with a new filename to save the
forecast. The NPZ takes about 542 MB and contains five arrays.

| Field | Meaning |
| --- | --- |
| `displacement_mm` | Float32 displacement vectors in mm, shape `(30, 1488757, 3)`. |
| `node_ids` | Solver node ID for each row of the displacement field. |
| `times_s` | Prediction times in seconds, from 0.005 to 0.150. |
| `speed_kmh` | Prescribed impact speed in km/h. |
| `release_sha` | SHA-256 digest of `model/model.json`. |

Use the last frame to find the node with the largest motion at 150 ms.

```python
import numpy as np

with np.load("prediction.npz", allow_pickle=False) as forecast:
    displacement = forecast["displacement_mm"][-1]
    magnitude = np.linalg.norm(displacement, axis=1)
    row = magnitude.argmax()
    print("Time (ms)", round(1000 * forecast["times_s"][-1]))
    print("Solver node ID", forecast["node_ids"][row])
    print("Displacement magnitude (mm)", magnitude[row])
```

For standalone inference, enter the extracted directory and run
`python -B predict.py --device cpu --check` or
`python -B predict.py --device cpu --threads 4 --out prediction.npz`.

### Forecast on a CUDA GPU

Use Linux with CUDA-enabled PyTorch, a matching CUDA toolkit and the
[Mamba extension](requirements-mamba.txt). The reference GPU environment used
PyTorch 2.13.0 with CUDA 13.0 and Mamba 2.2.6.post3. After installing the base
dependencies, run the following commands from the repository root.

```bash
python -m pip install setuptools wheel ninja
python -m pip install --no-build-isolation \
    -r examples/vehicle_crash/requirements-mamba.txt
python "$I/inference.py" --bundle "$B" --device cuda --check
python "$I/inference.py" --bundle "$B" --device cuda --out prediction-gpu.npz
```

The repository runner also accepts `--device auto`. It selects CUDA when
PyTorch detects CUDA and the Mamba package is present. Otherwise it uses CPU.
For repeat runs on a fixed GPU and software stack, use the repository runner
with `--deterministic`. The runner sets the cuBLAS workspace before CUDA
starts in the child process, fixes the PyTorch seed, disables cuDNN
benchmarking and requires deterministic PyTorch algorithms. Unsupported
operations may raise an error. Third-party kernels such as Mamba require
an explicit repeat check.

```bash
python "$I/inference.py" --bundle "$B" --device cuda --deterministic \
    --out repeat-1.npz
python "$I/inference.py" --bundle "$B" --device cuda --deterministic \
    --out repeat-2.npz
```

### Check the shared model and CPU prediction

Exact verification is the default. Choose the reference for your run.
The historical CUDA reference records one run with default settings.
The deterministic reference records a separate run on an H100.

```bash
python "$I/verify_release.py" --prediction prediction.npz
python "$I/verify_release.py" --prediction prediction-gpu.npz --prediction-device cuda
python "$I/verify_release.py" --prediction repeat-1.npz \
    --prediction-device cuda-deterministic
```

The [v4 reference hashes](reference/v4_parity.json) cover all 133,988,130
displacement components, solver node order, times, speed and model identity.
The CPU reference used Python 3.14.6, PyTorch 2.14.0, PhysicsNeMo 2.2.2,
NumPy 2.5.3 and four threads. Hardware, libraries and kernel choices can
change the last bits. A failed exact check never switches to a tolerance.

To check two runs of the same sample, use distinct output files. The
first command below requires zero numerical differences. The second uses
a separately verified CPU forecast as the baseline for a CUDA comparison.

```bash
python "$I/verify_release.py" --comparison-mode numerical \
    --reference-prediction repeat-1.npz --prediction repeat-2.npz \
    --max-rmse-mm 0 --max-node-error-mm 0
python "$I/verify_release.py" --comparison-mode numerical \
    --reference-prediction prediction.npz --prediction repeat-1.npz
```

Both files must match the selected release's array shapes, dtypes, node
order, time grid, speed and model identity. All displacements must be finite.
The verifier reports SHA-256 digests for both displacement arrays. A
`user-supplied` reference has no matching pinned displacement digest.
Check its provenance independently.

For each of the 44,662,710 node and frame pairs, the verifier computes the
Euclidean distance between the two 3D displacements. It reports the root
mean square of these distances and their maximum in mm. Both must be at
or below the chosen limits. Exceeding either limit prints the JSON report
and exits with status 1. The defaults (0.005 mm and 0.5 mm) are regression
limits for this sample, based on CPU and H100 replay differences. Adjust
them for your own hardware after establishing a baseline. The pooled
relative L2 norm is a diagnostic ratio (`null` for a zero reference).
Measuring accuracy against finite element simulations requires the
corresponding response data.

To compare the 30 packaged Python modules byte for byte, extract the
training revision from a local clone of [MezSolver-review][review]. The
current review checkout adds tensor checks, so its files differ from
the frozen source. Use a new directory for the historical snapshot.

```bash
M=physicsnemo/experimental/models/MezSolver
review="$PWD"
revision=08b4db30553e503a8c8c2db022bad7ac87ad1b9b
mkdir ./v4-source
git -C "$review" archive "$revision" "$M" | tar -xf - -C ./v4-source
python "$I/verify_release.py" --bundle "$B" --compare-source "./v4-source/$M"
```

### Which checkpoint produced the benchmark?

The [v4 checkpoint record](MezSolver_carcrash_test.json) identifies the
`joint_qs3` ensemble selected on the validation split after training from
random initialization on eight H100 GPUs. It combines `backbone.pt`,
`fullAqs3.pt`, `fullBqs3.pt`, `fullCqs3.pt` and `geometry.pt`. The
[reproduction report][report] covers model selection, training time and
limitations.

| Metric | Validation | Test |
| --- | ---: | ---: |
| Displacement magnitude RMSE | 2.7948 mm | 2.6121 mm |
| Displacement magnitude mean relative L2 error | 0.4820% | 0.4661% |
| 3D position RMSE | 4.2101 mm | 3.9380 mm |
| 3D position mean relative L2 error | 0.1644% | 0.1532% |
| Displacement vector mean relative L2 error | 0.7634% | 0.7259% |
| Displacement vector pooled relative L2 error | 0.9223% | 0.8662% |
| 3D position RMSE at 150 ms | 6.8678 mm | 6.3063 mm |

Use the Python standard library to recompute all seven metrics for both
splits from the [validation](reference/metrics/validation.csv) and
[test](reference/metrics/test.csv) tables in this checkout. The command
reads 720 archived frame records and requires no model weights.

```bash
python examples/vehicle_crash/inference/verify_release.py \
    --benchmark examples/vehicle_crash/reference/metrics
```

Each split covers 12 trajectories and 360 predicted frames. After excluding
frame zero and fixed barrier nodes, the validation and test sets contain
535,913,281 and 535,915,751 valid node–frame pairs, respectively. The
test speeds span 40.2–59.8 km/h on one mesh. These results measure speed
interpolation. The test split was reused for comparisons during development.

Position RMSE pools squared Euclidean distances across valid node–frame
pairs. Mean relative L2 error averages the ratio of the error norm to the
reference norm over frames. Pooled relative L2 error takes the ratio after
combining all frames. New training runs report their own
[validation metrics](training/README.md#monitor-and-verify).

### Verify an archived v3 run

The [v3 record](reference/v3.json) identifies the archived model and its
[original test results](reference/original.json). The v3 model uses the
same weights as the [first English release][legacy].
The [conversion record](reference/conversion.json) and
[paired CPU check](reference/parity.json) document the translation of 918 part
labels across 36 groups and the 3,433 matching tensor storage blocks.

To run the old sample, pass the [v3 ZIP][v3] to `download_assets.py` with
`--archive`, choose a separate directory and use `--bundled-model` with
`inference.py`. Select `--release v3` when verifying the
[archived CPU prediction](reference/v3_parity.json) or a previous GPU replay.
The replay directory must contain `comparison.json`, `frames.csv`,
`overall.csv` and `per_speed.csv` for all 12 test speeds.

```bash
python examples/vehicle_crash/inference/verify_release.py --release v3 \
    --gpu-replay /absolute/path/to/replay
```

## Check the training setup

In a fresh environment, follow the [model installation guide](../../README.md#install-the-models)
and install the [example dependencies](requirements.txt). For a training
host, first install CUDA-enabled PyTorch with NCCL. A CPU build suffices for
the two checks below. Both run without downloads, data or checkpoints.

```bash
python examples/vehicle_crash/training/run_all.py check
python examples/vehicle_crash/training/run_all.py --dry-run --num-gpus 2
```

`check` validates the three YAML files and exercises seam, decoder and
geometry logic. The preview prints commands for two GPU workers. It
creates no run and does not check data availability or device memory.

## Prepare the example

Full training requires the **external simulation histories** described
below. With only the public files, you can run the sample, check the
archived metrics, verify the mesh and graph, and preview all stages.

Use the [development environment](#check-the-training-setup) on one Linux host.
Install the [Mamba extension](requirements-mamba.txt) against the same
CUDA-enabled PyTorch and a matching CUDA toolkit. See the
[installation guide](../../docs/api/models/MezSolver.rst#install-mezsolver)
for the optional dependencies. Loading the published partition needs no METIS.

```bash
python -m pip install setuptools wheel ninja
python -m pip install --no-build-isolation \
    -r examples/vehicle_crash/requirements-mamba.txt
```

This checkout tracks all 13 [partition assets](vehicle_partition/README.md).
Fetch the two large files with Git LFS if they are still pointers.
Keep the release's single-frame sample separate from the training data.

```bash
git lfs pull --include="examples/vehicle_crash/vehicle_partition/assets/*"
python examples/vehicle_crash/preprocessing/verify_partition.py
```

For the offline training command below, [extract the v4 bundle](#run-the-released-model)
and verify the graph. Alternatively, use the [topology downloader](#static-topology)
and omit both topology flags when launching training.

```bash
python examples/vehicle_crash/preprocessing/download_topology.py --offline \
    --output MezSolver-v4/model/topology
```

The [partition manifest](vehicle_partition/manifest.json) fixes the node
order, normalization and split. Provide the external simulation dataset
under `examples/vehicle_crash/vehicle_partition/training_hdf5/`, or link
that directory to the dataset. For a separate partition tree, pass its
root to `--partition`. Copy the manifest into that root so its relative
paths resolve there. See the [data layout](training/README.md#vehicle-data-layout)
for the complete file list, array shapes and units.

## Launch

Run [preflight](training/README.md#check-your-gpus) on the training host.
It checks the Mamba kernel on each selected GPU and an NCCL all-reduce.
It needs no vehicle data. Set `--num-gpus` to the desired local worker
count. If omitted, the launcher uses `NUM_GPUS` or all visible GPUs.

```bash
python examples/vehicle_crash/training/run_all.py preflight --num-gpus 2
```

### Run all three stages

Allow more than 243 GiB of fast scratch space and check the
[memory settings](training/README.md#memory-and-precision) first. Set two
unused, separate absolute paths. Start one Python process outside `torchrun`.
The launcher initializes the model randomly and uses the graph verified above.

```bash
OUT="$PWD/runs/vehicle"
WORK=/scratch/vehicle
python examples/vehicle_crash/training/run_all.py train --num-gpus 2 \
    --checkpoint-encoder --cache-device cpu \
    --topology-dir "$PWD/MezSolver-v4/model/topology" --offline \
    --output-dir "$OUT" --work-dir "$WORK"
```

You can omit the `train` subcommand. To fetch the
graph automatically instead, omit both `--topology-dir` and `--offline`.
See [Monitor and verify](training/README.md#monitor-and-verify) for logs,
validation scores and release checks.

### Run individual stages

For manual control, start a separate run.
The [stage commands](training/README.md#run-one-stage-at-a-time)
use `train_stage_1.py`, `train_stage_2.py` and `train_stage_3.py`.
Pass hardware options to stage 1 and reuse its output directory for
stages 2 and 3.

### Resume an interrupted run

Use the saved launcher after resolving the failure. Preserve the original
work directory, partition, worker count and environment.

```bash
python "$OUT/run_all.py" resume
```

Recovery skips completed steps. An unfinished step can restart from the
beginning. See the [recovery guide](training/README.md#resume-a-run)
and [troubleshooting](training/README.md#troubleshooting).

## Static topology

The training launcher downloads missing graph files to
`examples/vehicle_crash/topology/` and verifies their hashes. To prepare the
graph separately, use the [topology downloader](preprocessing/download_topology.py).
The second command checks the local files without network access.

```bash
python examples/vehicle_crash/preprocessing/download_topology.py
python examples/vehicle_crash/preprocessing/download_topology.py --offline
```

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| [graph.npz][npz] | 331,411,341 | `1c320fe7fd9d612a909bdc75a8e7433e76643dfcfa77c6606e24beb3036748ea` |
| [graph.json][meta] | 928 | `a3726eb23c4fb5b3522ffd39a855950f4c8a97c031ee60e73ae131631b2e6bc5` |

To reuse the extracted graph, add
`--topology-dir /absolute/path/to/MezSolver-v4/model/topology --offline`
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

```bash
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

[zip]: https://github.com/TSYG-Beijing/MezSolver-review/releases/download/MezSolver_carcrash_test-v4/MezSolver_carcrash.zip
[release]: https://github.com/TSYG-Beijing/MezSolver-review/releases/tag/MezSolver_carcrash_test-v4
[report]: ../../docs/benchmarks/yaris-1214/reproduction-v4.md
[review]: https://github.com/TSYG-Beijing/MezSolver-review
[v3]: https://github.com/TSYG-Beijing/MezSolver-review/releases/download/MezSolver_carcrash_test-v3/MezSolver_carcrash.zip
[legacy]: https://github.com/TSYG-Beijing/MezSolver-review/releases/tag/MezSolver_carcrash_test
[checksum]: https://github.com/TSYG-Beijing/MezSolver-review/releases/download/MezSolver_carcrash_test-v4/MezSolver_carcrash.zip.sha256
[npz]: https://github.com/TSYG-Beijing/MezSolver-review/releases/download/MezSolver_carcrash_test/graph.npz
[meta]: https://github.com/TSYG-Beijing/MezSolver-review/releases/download/MezSolver_carcrash_test/graph.json
