# MezSolver_carcrash_test

This fixed-mesh example forecasts three displacement components over 150 ms of
frontal impact. The initial mesh, prescribed speed and frame-zero observations
are available at prediction time. Only the training and validation sets take
part in fitting and model selection. The split contains 92 training, 12
validation and 12 test trajectories.

- [Model API and call sites](../../docs/api/models/partitioned_mesh.rst)
- [Python launcher](branch_decoder/recipes/MezSolver_carcrash_test/train.py)
- [Static topology](#static-topology)
- [Training recipe and YAML options](branch_decoder/recipes/MezSolver_carcrash_test/README.md)
- [Mesh partitioning and visualizations](vehicle_partition/PARTITIONING.md)
- [Reference release and measured errors](MezSolver_carcrash_test.json)
- [Data contract](../structural_mechanics/partitioned_mesh_displacement/DATA_FORMAT.md)
- [CPU example with synthetic data](../structural_mechanics/partitioned_mesh_displacement/README.md)

## Run the released model

From the repository root, use [download_assets.py](download_assets.py)
to verify and extract the pinned [v2 release][release] into a new directory.
Follow the bundle's `ENVIRONMENT.md` to install the inference dependencies.

```bash
V=examples/vehicle_crash
BUNDLE="$PWD/MezSolver_carcrash_test"
python "$V/download_assets.py" --output "$BUNDLE"
python "$V/verify_release.py" --bundle "$BUNDLE" --model "$BUNDLE/model" --benchmark "$BUNDLE/benchmark"
python "$V/inference.py" --bundle "$BUNDLE" --device cpu --check
python "$V/inference.py" --bundle "$BUNDLE" --device cpu --out prediction.npz
```

For offline setup, add `--archive /path/to/MezSolver_carcrash.zip` to the
download command. [inference.py](inference.py) verifies the entire package
before running its matching predictor. The separate `--gpu-replay DIRECTORY`
option of [verify_release.py](verify_release.py) checks an existing local
replay against the release hashes and all 12 test speeds. Supply
`comparison.json`, `frames.csv`, `overall.csv` and `per_speed.csv` in that
directory. The verifier reads aggregate records and runs on CPU.

### Manual setup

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

For v2, the first command checks 108 model files and recomputes the seven
archived test metrics. The second loads the networks and verifies the mesh and node
assignments. The third writes a new NPZ file of about 542 MB. Its
`displacement_mm` array has shape `(30, 1488757, 3)` and follows `node_ids`
in solver order. The first prediction is at 5 ms and the last at 150 ms.
For GPU inference, see the CUDA and Mamba requirements in `ENVIRONMENT.md`.

To verify the download before extraction, save the [SHA-256 file][checksum]
beside the ZIP and run `sha256sum -c MezSolver_carcrash.zip.sha256`.
On Windows, run `Get-FileHash .\MezSolver_carcrash.zip -Algorithm SHA256`
and compare its output with the [recorded digest](reference/MezSolver_carcrash.zip.sha256).

### Check the shared model and CPU prediction

The v2 runtime loads the installed
`physicsnemo.experimental.models.partitioned_mesh.model` when its sources
match the archive. A stock PhysicsNeMo installation without that package
uses the bundled copy of the same 11 Python files. A conflicting installation
raises an error. The loader prints the spatial and temporal class paths.
The vehicle adapter binds the saved part groups and detail slots.

All five weight files, the training record and the mesh match the
[first English release][legacy]. The new `model/runtime.json` identifies the
active inference code separately from the original training source hashes.
For earlier local archives, use `--archive` to select the exact ZIP. Network
downloads accept only the v2 digest.

From the repository root, compare the extracted model sources with this
checkout. The second command optionally checks a four-thread CPU prediction
against the [original sample fingerprints](reference/v2_parity.json).

```bash
python "$V/verify_release.py" --bundle "$BUNDLE" --compare-source physicsnemo/experimental/models/partitioned_mesh
python "$V/verify_release.py" --prediction prediction.npz
```

On the bundled 46.7 km/h sample, v2 matched all 133,988,130 float32
displacement components from the first English release exactly. The maximum
absolute difference over 30 frames was 0 mm. The prediction check also
covers solver IDs, timestamps, speed and model identity. It requires identical bits.
Different hardware, thread counts or math libraries can change rounding.
Use the environment in the reference file for this regression check.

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

[zip]: https://github.com/TSYG-Beijing/MezSolver-review/releases/download/MezSolver_carcrash_test-v2/MezSolver_carcrash.zip
[release]: https://github.com/TSYG-Beijing/MezSolver-review/releases/tag/MezSolver_carcrash_test-v2
[legacy]: https://github.com/TSYG-Beijing/MezSolver-review/releases/tag/MezSolver_carcrash_test
[checksum]: https://github.com/TSYG-Beijing/MezSolver-review/releases/download/MezSolver_carcrash_test-v2/MezSolver_carcrash.zip.sha256

## Prepare the example

Use the [review installation guide](../../README.md#install-the-models).
Use the synthetic training example for CPU development. Full vehicle
training requires one Linux host with CUDA GPUs, NCCL, a suitable CUDA
toolkit and the matching selective scan extension. The launcher selects BF16
when every chosen device supports it natively and FP32 otherwise.

```bash
GEN=examples/structural_mechanics/partitioned_mesh_displacement
python -m pip install -r "$GEN/requirements.txt"
python -m pip install --no-build-isolation -r "$GEN/requirements-mamba.txt"
RECIPE=examples/vehicle_crash/branch_decoder/recipes/MezSolver_carcrash_test
python "$RECIPE/train.py" preflight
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

## Static topology

The launcher fetches missing files to `examples/vehicle_crash/topology/`
and verifies their SHA-256 digests before starting the workers. You can also
[run the downloader](download_topology.py) separately, without a GPU, the
simulation histories or the checkpoint ZIP.

```bash
python examples/vehicle_crash/download_topology.py
python examples/vehicle_crash/download_topology.py --offline
```

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| [graph.npz][npz] | 331,411,341 | `1c320fe7fd9d612a909bdc75a8e7433e76643dfcfa77c6606e24beb3036748ea` |
| [graph.json][meta] | 928 | `a3726eb23c4fb5b3522ffd39a855950f4c8a97c031ee60e73ae131631b2e6bc5` |

To reuse an extracted model bundle, pass
`--topology-dir /absolute/path/to/model/topology --offline` to the Python
trainer or set `TOPOLOGY_DIR`. Keep both files together. The downloader
refuses to replace an existing file with an unexpected digest.

If an existing run stopped because the graph was missing, target that
run's topology folder directly. Use the matching launcher for that run.
Do not replace any model files or start a fresh run in its output folder.

```bash
python examples/vehicle_crash/download_topology.py \
    --output "${OUTPUT_DIR:?Set the existing run path}/geometry/topology"
```

[npz]: https://github.com/TSYG-Beijing/MezSolver-review/releases/download/MezSolver_carcrash_test/graph.npz
[meta]: https://github.com/TSYG-Beijing/MezSolver-review/releases/download/MezSolver_carcrash_test/graph.json

### Where the graph comes from

The model's [patch sampler][patch] constructs mini-batches from the partition.
The [joint decoder][joint] and [geometry corrector][geo] instead read the
vehicle's precomputed reference graph. It contains 1,488,757 nodes,
3,195,891 edges, 2,382,754 adjacent face pairs, shared-node constraints,
neighborhood weights and static features. The JSON file stores identity
checks and graph statistics.

### Reconstruct the partition

The [partition guide][rebuild] covers the response-based candidate,
the archived physical labels and the whole-part merge. The independent
[builder](vehicle_partition/build_partition.py) reconstructs the region
graph and optional encoder and element fields. Supply its byte-identical
mesh to the topology builder using the optional `--mesh` argument.

[rebuild]: vehicle_partition/PARTITIONING.md#rebuild-the-training-mesh

### Regenerate the graph from local FE data

Use the [model preprocessing API][preprocess] for a new mesh. The
[vehicle adapter](build_topology.py) replays the fixed reference using
[its group IDs and feature scales](topology_config.json). It needs the
installed model package, the public partition and **one** local input.

| Option | Local input |
| --- | --- |
| `--surface` | Complete shell and solid surface with `xyz`, `node_ids`, zero-based triangle rows `tri`, per-triangle `pid` and original `element_row` |
| `--faces` | Original adjacent-face archive containing `quad`, `pid`, `xyz_sha` and `node_sha` |

The additional inputs are external. The partition contains shell
triangles only. Download the [verified graph pair](#static-topology)
if you do not have either source. Graph construction uses only
the reference geometry and topology.

From the repository root, choose one of these commands. Each output
directory must be new.

```bash
V=examples/vehicle_crash
python "$V/build_topology.py" --surface /path/to/mesh.npz --output ./rebuilt
python "$V/build_topology.py" --faces /path/to/faces12.npz --output ./cached
```

With `--surface` the adapter checks node order, removes redundant skins
and pairs triangles across real element boundaries. It verifies both
uncompressed hinge arrays against the canonical archive before recording
that archive's identity. This avoids differences in DEFLATE compression
between platforms. With `--faces` it verifies the archive itself.
Both paths build all graph arrays and check both published SHA-256
values before exposing the directory. Use
`--topology-dir ./rebuilt --offline` with the training launcher.

The reference replay from 2,678,184 surface triangles reproduced all
14 arrays, including the 16 static channels and the normalized weights.
Both serialized files matched the release byte for byte. No model weights
or simulation histories are required.

[preprocess]: ../../docs/api/models/partitioned_mesh.rst#build-a-finite-element-graph-on-cpu

[patch]: branch_decoder/recipes/MezSolver_carcrash_test/training/displacement/graph.py
[joint]: branch_decoder/recipes/MezSolver_carcrash_test/joint/joint_topology.py
[geo]: branch_decoder/recipes/MezSolver_carcrash_test/geometry/model_geo.py

## Launch

Run the synthetic checks and preview a two-GPU plan without running a fit.
Both commands work on CPU. For training, first prepare the partition and
trajectories above and choose unused absolute paths for results and scratch
storage. The launcher starts one worker per selected GPU on a single host.

```bash
RECIPE=examples/vehicle_crash/branch_decoder/recipes/MezSolver_carcrash_test
python "$RECIPE/train.py" check
python "$RECIPE/train.py" train --num-gpus 2 --dry-run
python "$RECIPE/train.py" train --num-gpus 2 \
    --output-dir "$PWD/runs/vehicle-2gpu" --work-dir /scratch/vehicle-2gpu
```

Omit `--num-gpus` to use all visible GPUs when `NUM_GPUS` is unset.
Run `python "$RECIPE/train.py" preflight --num-gpus 2` to test both GPU
kernels and communication without the dataset. See the [batch and memory
settings](branch_decoder/recipes/MezSolver_carcrash_test/README.md#effective-batch-size)
for uneven worker counts, FP32, encoder checkpointing and host caches.

The Python entry point needs no shell scripts. The optional wrapper
`bash "$RECIPE/train.sh" train --num-gpus 2` calls the same launcher.
See the [recipe](branch_decoder/recipes/MezSolver_carcrash_test/README.md)
for environment variables, recovery and storage requirements.
