**English** · [简体中文](README.zh-CN.md)

# MezSolver vehicle crash prediction

[`MezSolver_carcrash_test`](examples/vehicle_crash/training/README.md) predicts the three displacement components at 5 ms intervals through 150 ms. A partitioned mesh encoder and a temporal model predict motion from the initial mesh, initial state and prescribed speed. Part decoders and a geometry correction network refine local deformation.

## v4 validation and test results

[Full reproduction report](docs/benchmarks/yaris-1214/reproduction-v4.md) · [中文复现报告](docs/benchmarks/yaris-1214/reproduction-v4.zh-CN.md) · [v4 release](https://github.com/TSYG-Beijing/MezSolver-review/releases/tag/MezSolver_carcrash_test-v4) · [Download weights and inference code (1.11 GB)](https://github.com/TSYG-Beijing/MezSolver-review/releases/download/MezSolver_carcrash_test-v4/MezSolver_carcrash.zip)

We trained MezSolver from random initialization on **8 NVIDIA H100 GPUs** using a precomputed mesh partition and graph. The three stages, export and validation took **1 h 56 min 38 s**. We trained on 92 trajectories, selected checkpoints on 12 validation trajectories and scored the frozen model on 12 separate test trajectories. Each split below covers 360 predicted frames.

| Metric | [Validation](docs/benchmarks/yaris-1214/metrics-v4/validation.csv) | [Test](docs/benchmarks/yaris-1214/metrics-v4/test.csv) |
| --- | ---: | ---: |
| Displacement magnitude RMSE | **2.7948 mm** | **2.6121 mm** |
| Mean relative L2, displacement magnitude | 0.4820% | 0.4661% |
| 3D position RMSE | **4.2101 mm** | **3.9380 mm** |
| Mean relative L2, position | 0.1644% | 0.1532% |
| Mean relative L2, displacement vector | 0.7634% | 0.7259% |
| Pooled relative L2, displacement vector | 0.9223% | 0.8662% |
| 3D position RMSE at 150 ms | 6.8678 mm | 6.3063 mm |

On the same test set, v4 reduced position RMSE by 0.0098 mm and increased displacement magnitude RMSE by 0.0071 mm relative to [v3](https://github.com/TSYG-Beijing/MezSolver-review/releases/tag/MezSolver_carcrash_test-v3). Both changes were below 0.3%. The test speeds span 40.2–59.8 km/h on a single vehicle mesh, so these results measure interpolation within the training range.

## Run the v4 sample on CPU

From the repository root, use a fresh environment with Python 3.11 or later and a compatible PyTorch installation. Choose a new extraction directory and an unused output filename.

```bash
python -m pip install nvidia-physicsnemo==2.2.2 numpy h5py jaxtyping packaging omegaconf
python examples/vehicle_crash/inference/download_assets.py --output MezSolver-v4
python examples/vehicle_crash/inference/verify_release.py --bundle MezSolver-v4 --model MezSolver-v4/model --benchmark docs/benchmarks/yaris-1214/metrics-v4
python examples/vehicle_crash/inference/inference.py --bundle MezSolver-v4 --device cpu --check
python examples/vehicle_crash/inference/inference.py --bundle MezSolver-v4 --device cpu --threads 4 --out prediction.npz
```

The runner automatically loads the verified v4 model snapshot. The **46.7 km/h** sample produces 30 displacement fields over 1,488,757 nodes in `prediction.npz` (about 542 MB). The verifier recomputes both sets of metrics from the archived frame statistics. Repeating inference on all 24 trajectories requires the external simulation data.

[Inference guide and CUDA instructions](examples/vehicle_crash/README.md#run-the-released-model) · [ZIP checksum](examples/vehicle_crash/reference/MezSolver_carcrash.zip.sha256) · [Check the metrics without downloading weights](#run-the-checks)

## Check CUDA repeatability

On the **46.7 km/h** sample, two deterministic runs on the same H100 produced identical NPZ files. The [PhysicsNeMo fork at `fd67d5b818e7`](https://github.com/TSYG-Beijing/physicsnemo/commit/fd67d5b818e70e10f8b7d730bacfdb6f9a0cdd41) also matched all 133,988,130 displacement components when tested separately with the v4 weights. The repository runner uses the frozen model in the release archive.

After [setting up CUDA and Mamba](examples/vehicle_crash/README.md#forecast-on-a-cuda-gpu), use the extracted bundle above and two new output paths.

```bash
I=examples/vehicle_crash/inference
python "$I/inference.py" --bundle MezSolver-v4 --device cuda --deterministic --out first.npz
python "$I/inference.py" --bundle MezSolver-v4 --device cuda --deterministic --out second.npz
python "$I/verify_release.py" --comparison-mode numerical \
    --reference-prediction first.npz --prediction second.npz \
    --max-rmse-mm 0 --max-node-error-mm 0
```

The deterministic H100 and four-thread CPU predictions differed by **0.002477 mm** in nodal RMSE, with a maximum distance of **0.286175 mm**. See the [reproduction report](docs/benchmarks/yaris-1214/reproduction-v4.md#deterministic-cuda-inference) for the test scope and [verification guide](examples/vehicle_crash/README.md#check-the-shared-model-and-cpu-prediction) for exact hashes and cross-device comparisons.

## Model and training resources

| Entry point | Purpose |
| --- | --- |
| [Model API and call sites](docs/api/models/MezSolver.rst) | [Encoding, temporal prediction and nodal decoding](docs/api/models/MezSolver.rst#model-interface) · [Vehicle training workflow](docs/api/models/MezSolver.rst#trace-the-vehicle-workflow) |
| [Mesh partition API](docs/api/models/MezSolver.rst#partition-a-finite-element-mesh) | [Optional engineering adjustments](docs/api/models/MezSolver.rst#optional-engineering-adjustments) · [Reconstruct the 5,055 training regions](examples/vehicle_crash/vehicle_partition/PARTITIONING.md#rebuild-the-training-mesh) |
| [Finite-element preprocessing](docs/api/models/MezSolver.rst#build-a-finite-element-graph-on-cpu) | [Rebuild the reference graph](examples/vehicle_crash/README.md#regenerate-the-graph-from-local-fe-data) |
| [Vehicle training entry point](examples/vehicle_crash/training/run_all.py) | [Python launch and GPU selection](examples/vehicle_crash/training/README.md) · [Fetch or verify the static graph](examples/vehicle_crash/README.md#static-topology) · [Training code map](examples/vehicle_crash/training/README.md#find-the-training-code) · [Monitor progress](examples/vehicle_crash/training/README.md#monitor-and-verify) |
| [Individual training stages](examples/vehicle_crash/training/README.md#run-one-stage-at-a-time) | [1. Spatial autoencoder](examples/vehicle_crash/training/train_stage_1.py) · [2. Temporal predictor](examples/vehicle_crash/training/train_stage_2.py) · [3. Residuals, joint tuning and geometry](examples/vehicle_crash/training/train_stage_3.py) · [YAML files](examples/vehicle_crash/training/config) |
| [GPU configuration](docs/api/models/MezSolver.rst#configure-vehicle-training-on-one-or-more-gpus) | [Check each GPU and NCCL](examples/vehicle_crash/training/README.md#check-your-gpus) · [Adjust batch size, precision and cache placement](examples/vehicle_crash/training/README.md#effective-batch-size) |
| [Inference from the repository](examples/vehicle_crash/README.md#run-the-released-model) | [Download and extract](examples/vehicle_crash/inference/download_assets.py) · [Verify the release](examples/vehicle_crash/inference/verify_release.py) · [Run inference](examples/vehicle_crash/inference/inference.py) |
| [Shared models](physicsnemo/experimental/models/MezSolver/model.py) | Partitioned autoencoder, trajectory predictor and mesh correction network |
| [Vehicle example](examples/vehicle_crash/README.md) | Prepare the 5,055-region mesh, external trajectories and topology |
| [Mesh partitioning](examples/vehicle_crash/vehicle_partition/PARTITIONING.md) | [Compare the automatic and adjusted partitions](examples/vehicle_crash/vehicle_partition/PARTITIONING.md#optional-engineering-adjustments), replay the cabin merge and inspect the vehicle and wheel partitions |
| [v4 model record](examples/vehicle_crash/MezSolver_carcrash_test.json) | Model digests and evaluation metrics |

## MezSolver Vehicle Crash Case Study

The animation, contour maps, curves and model comparisons below use the **archived v3 reference results**. The [v4 reproduction report](docs/benchmarks/yaris-1214/reproduction-v4.md) covers the new eight-GPU run.

![FE and MezSolver side by side at 46.0 km/h from 0 to 150 ms, with the full vehicle, longitudinal half-section and front end](docs/benchmarks/yaris-1214/figures/46.0-kmh-crash.gif)

**46.0 km/h · 0–150 ms** — The finite element (FE) simulation is on the left and MezSolver is on the right. The three views show the full vehicle, a longitudinal half-section and the front end. Both columns follow the initial state and all 30 original frames in sync. Color shows displacement magnitude.

[Full report in English](docs/benchmarks/yaris-1214/README.en.md) · [中文完整报告](docs/benchmarks/yaris-1214/README.md) · [Per-case results](docs/benchmarks/yaris-1214/cases.csv) · [Per-frame results](docs/benchmarks/yaris-1214/frames.csv)

**MezSolver** had the lowest displacement magnitude and 3D position RMSE in each of the 12 held-out cases. Compared with GeoTransolver, the pooled errors were **66.67%** and **56.33%** lower.

The GeoTransolver, HMGN and GNN + Temporal baselines all used NVIDIA PhysicsNeMo’s native model code. The four models used the same finite element mesh and the same training, validation and test split. Test speeds covered the 40–60 km/h range. Each case had 30 output times from 5 to 150 ms. Each model was evaluated on 535,915,751 valid node-frames. Each test speed was within 0.2 km/h of a training speed. Displayed speeds are rounded to one decimal place.

| Model | Magnitude<br>RMSE (mm) | Magnitude<br>mean rel. L2 (%) | Position<br>RMSE (mm) | Position<br>mean rel. L2 (%) | Displacement vector<br>mean rel. L2 (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| MezSolver | **2.605** | **0.4649** | **3.948** | **0.1536** | **0.7278** |
| GeoTransolver | 7.816 | 1.9267 | 9.039 | 0.4067 | 2.2026 |
| HMGN | 41.551 | 8.8930 | 56.067 | 2.4753 | 12.0940 |
| GNN + Temporal | 85.864 | 17.6821 | 98.990 | 4.2522 | 20.7116 |

### Full-vehicle 3D contour maps

The FE reference and both models share a camera and true deformation scale. The displacement maps use 0–1,000 mm. Each signed error map shows **prediction minus FE** on the FE surface. We compare displacement lengths for magnitude and subtract matching X, Y and Z coordinates for position. The full-vehicle coolwarm scale runs from −100 to +100 mm, with blue for negative values, gray for zero and red for positive values.

**46.0 km/h · 150 ms** — [Signed magnitude error](docs/benchmarks/yaris-1214/figures/46.0-kmh-150ms-mag-error.png) · [Signed X, Y, Z errors](docs/benchmarks/yaris-1214/figures/46.0-kmh-150ms-error.png) · [Hood profile](docs/benchmarks/yaris-1214/figures/46.0-kmh-profile.png) · [Time history](docs/benchmarks/yaris-1214/figures/46.0-kmh-history.png)

![46.0 km/h · 150 ms · full-vehicle displacement for FE, MezSolver and GeoTransolver](docs/benchmarks/yaris-1214/figures/46.0-kmh-150ms.png)

**57.6 km/h · 150 ms** — [Signed magnitude error](docs/benchmarks/yaris-1214/figures/57.6-kmh-150ms-mag-error.png) · [Signed X, Y, Z errors](docs/benchmarks/yaris-1214/figures/57.6-kmh-150ms-error.png) · [Hood profile](docs/benchmarks/yaris-1214/figures/57.6-kmh-profile.png) · [Time history](docs/benchmarks/yaris-1214/figures/57.6-kmh-history.png)

![57.6 km/h · 150 ms · full-vehicle displacement for FE, MezSolver and GeoTransolver](docs/benchmarks/yaris-1214/figures/57.6-kmh-150ms.png)

Across the two speeds shown, MezSolver had the lowest magnitude and position RMSE at **all 30 time steps**. At 57.6 km/h its full-trajectory position RMSE was 4.369 mm, compared with 10.715 mm for GeoTransolver.

### Longitudinal half-section comparison

![FE, MezSolver and GeoTransolver at 46.0 km/h in three longitudinal half-section views taken at 35, 75 and 150 ms](docs/benchmarks/yaris-1214/figures/46.0-kmh-half-section.png)

**46.0 km/h** — Rows show 35, 75 and 150 ms. Compare the driver’s side of the front compartment, steering wheel and seats in the FE, MezSolver and GeoTransolver columns. All nine views use the same camera and a 0–1,250 mm displacement scale.

Across 30 prediction times, 3D position RMSE on the retained half was **2.219 mm** for MezSolver and **7.777 mm** for GeoTransolver. MezSolver had the lower RMSE at every time step. [Half-vehicle data by frame](docs/benchmarks/yaris-1214/half-section.csv)

### Error distributions across both cases

The table and plot compare the two models with the lowest overall position RMSE. Each percentile in the table pools all valid 3D point distances for a case over 30 frames. The plot shows each time step separately.

| Speed (km/h) | Model | Magnitude<br>RMSE (mm) | Position<br>RMSE (mm) | Mean distance<br>(mm) | P95<br>(mm) | P99<br>(mm) | Over 10 mm<br>(%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 46.0 | MezSolver | **1.099** | **2.286** | **1.464** | **4.407** | **7.613** | **0.444** |
| 46.0 | GeoTransolver | 6.775 | 7.756 | 5.738 | 15.456 | 25.744 | 13.503 |
| 57.6 | MezSolver | **2.884** | **4.369** | **2.919** | **8.046** | **15.622** | **3.213** |
| 57.6 | GeoTransolver | 9.397 | 10.715 | 8.331 | 21.247 | 33.013 | 27.736 |

![Displacement magnitude RMSE, position RMSE and 95th percentile of point distances over time](docs/benchmarks/yaris-1214/figures/focus-errors.png)

At 57.6 km/h, MezSolver reduced X, Y and Z component RMSE by 68.87%, 22.27% and 42.63% relative to GeoTransolver. The fraction of node-frames with position errors above 20 mm was 0.415% for MezSolver and 5.953% for GeoTransolver.

[Four-model error table](docs/benchmarks/yaris-1214/focus-errors.csv) · [Frame-level errors](docs/benchmarks/yaris-1214/focus-time.csv) · [Component data](docs/benchmarks/yaris-1214/focus-parts.csv)

### Front bumper beam and hood deformation

All maps show 150 ms at true scale. The left column shows 46.0 km/h and the right column shows 57.6 km/h. The beam is the structural member behind the front fascia. The hood maps show the entire outer panel.

**Front bumper beam displacement.** At 150 ms, MezSolver’s magnitude RMSE was 1.276 mm at 46.0 km/h and 1.971 mm at 57.6 km/h.

![Front bumper beam displacement at 150 ms for 46.0 and 57.6 km/h](docs/benchmarks/yaris-1214/figures/beam-displacement.png)

**Front bumper beam bending.** Colors show absolute changes in dihedral angle from the initial mesh on a 0–30° scale. RMSE compares signed changes with FE on 5,408 shared edges. Values above 30° remain in the statistics.

![Dihedral-angle changes on the front bumper beam at 46.0 and 57.6 km/h](docs/benchmarks/yaris-1214/figures/beam-angles.png)

**Hood deformation.** Each row shows the deformed hood colored by displacement magnitude on the same 0–400 mm scale.

![Full hood outer panel displacement at 46.0 and 57.6 km/h, 150 ms](docs/benchmarks/yaris-1214/figures/hood-displacement.png)

At 46.0 km/h, hood displacement magnitude RMSE was **4.077 mm** for MezSolver and 9.869 mm for GeoTransolver. At 57.6 km/h it was **5.949 mm** and 13.226 mm, respectively.

[Signed beam angle error](docs/benchmarks/yaris-1214/figures/beam-error.png) · [Hood position errors by axis](docs/benchmarks/yaris-1214/figures/hood-error.png) · [Per-case bending metrics](docs/benchmarks/yaris-1214/bend-comparison.csv)

### Component profiles by impact speed

Read across each row to compare the same component at **40.2, 46.0 and 57.6 km/h** at **150 ms**. The dark dashed line shows FE, green shows MezSolver and blue shows GeoTransolver. Each row uses the same vehicle coordinates and axis limits across speeds, preserving translation, rotation and bending.

![Final profiles of four components at three impact speeds for FE, MezSolver and GeoTransolver](docs/benchmarks/yaris-1214/figures/material-sections.png)

Of the three speeds shown, the outer hood profile reached its lowest point at 46.0 km/h. Its height was 806.9 mm for FE, 809.8 mm for MezSolver and 810.6 mm for GeoTransolver.

Across the four components and 12 test speeds, MezSolver had a lower profile position RMSE than GeoTransolver in **44 of 48** comparisons and a lower shape RMSE after removing translation in **46 of 48**.

**Profiles at all 12 speeds**　[Hood outer panel](docs/benchmarks/yaris-1214/figures/profiles/hood-outer.png) · [Hood inner panel](docs/benchmarks/yaris-1214/figures/profiles/hood-inner.png) · [Front fascia](docs/benchmarks/yaris-1214/figures/profiles/front-fascia.png) · [Front bumper beam](docs/benchmarks/yaris-1214/figures/profiles/bumper-beam.png)

[Methods and results](docs/benchmarks/yaris-1214/README.en.md#component-profiles-by-impact-speed) · [All 48 section results](docs/benchmarks/yaris-1214/section-candidates.csv)

### Bending through time

The time histories compare dihedral angle errors on the beam and at the central hood bend over 30 frames. The right panels show all 12 cases in order of impact speed. The highlighted columns mark 46.0 and 57.6 km/h.

![Bumper beam and hood bend errors over time and across the 12 impact cases](docs/benchmarks/yaris-1214/figures/bend-history.png)

[Frame-level bending data](docs/benchmarks/yaris-1214/selected-angle-time.csv) · [Comparison by case](docs/benchmarks/yaris-1214/bend-comparison.csv)

### Error evolution over time

![Displacement magnitude, position and hood response errors over time](docs/benchmarks/yaris-1214/figures/errors-vs-time-en.png)

## Install the models

Use a clean environment with Python 3.11–3.14 and a compatible PyTorch build. Run these commands from the review repository root. Use a fresh PhysicsNeMo directory to isolate the experimental package.

See [optional dependencies](docs/optional-dependencies.md) for weighted
METIS cuts and fused CUDA scans. The [partition verification](examples/vehicle_crash/vehicle_partition/PARTITIONING.md#stretch-precision-and-replay)
covers rigid translation and byte-level reproduction of the 5,055-region mesh.

The vehicle example contains its own [training helpers](examples/vehicle_crash/training/mezsolver_training/)
and [requirements](examples/vehicle_crash/requirements.txt). The launcher
saves the training sources and configuration with each run. Resume an
existing run with its saved scripts and matching model version. See the
[vehicle data layout](examples/vehicle_crash/training/README.md#vehicle-data-layout)
for input files, fields and units.

```bash
git clone https://github.com/NVIDIA/physicsnemo.git ../physicsnemo-mezsolver
git -C ../physicsnemo-mezsolver checkout f894513090064ca1181f074c5e7a4ce454de4a14
cp -R physicsnemo/experimental/models/MezSolver ../physicsnemo-mezsolver/physicsnemo/experimental/models/
python -m pip install -e ../physicsnemo-mezsolver
python -m pip install -r examples/vehicle_crash/requirements.txt
python -m pip install pytest
python -c "from physicsnemo.experimental.models.MezSolver.model import PartitionAutoencoder, TemporalPredictor"
python -c "from physicsnemo.experimental.models.MezSolver.training.trajectory import predict_trajectory"
```

## Run the checks

Run the model and vehicle regression tests and check the three training stages. To recompute only the v4 metrics, run the last command with Python 3.11 or later. It reads 360 validation and 360 test frame records. No weights, simulation histories or GPU are required for this calculation.

```bash
python -m pytest -q test/experimental/models/MezSolver examples/vehicle_crash
python examples/vehicle_crash/training/run_all.py check
python examples/vehicle_crash/inference/verify_release.py --benchmark docs/benchmarks/yaris-1214/metrics-v4
```

To check the archived MezSolver results in the four-model comparison above, select [v3](https://github.com/TSYG-Beijing/MezSolver-review/releases/tag/MezSolver_carcrash_test-v3) explicitly.

```bash
python examples/vehicle_crash/inference/verify_release.py --release v3 --benchmark docs/benchmarks/yaris-1214
```

[Shared model and CPU prediction checks](examples/vehicle_crash/README.md#check-the-shared-model-and-cpu-prediction) · [Historical label conversion check](examples/vehicle_crash/reference/parity.json)

See [LICENSE.txt](LICENSE.txt) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
