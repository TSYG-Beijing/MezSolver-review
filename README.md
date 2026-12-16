**English** · [简体中文](README.zh-CN.md)

# MezSolver vehicle crash prediction

[`MezSolver_carcrash_test`](examples/vehicle_crash/training/README.md) predicts the three displacement components at 5 ms intervals through 150 ms. A partitioned mesh encoder and a temporal model predict motion from the initial mesh, initial state and prescribed speed. Part decoders and a geometry correction network refine local deformation.

| Entry point | Purpose |
| --- | --- |
| [Model API and call sites](docs/api/models/MezSolver.rst) | [Runnable CPU example](docs/api/predict_partitioned_mesh.py) · Trace encoding, time prediction and nodal decoding |
| [Mesh partition API](docs/api/models/MezSolver.rst#partition-a-finite-element-mesh) | [CPU example](docs/api/partition_mesh.py) · [Optional engineering adjustments](docs/api/models/MezSolver.rst#optional-engineering-adjustments) · [Reconstruct the 5,055 training regions](examples/vehicle_crash/vehicle_partition/PARTITIONING.md#rebuild-the-training-mesh) |
| [Finite-element preprocessing](docs/api/models/MezSolver.rst#build-a-finite-element-graph-on-cpu) | [CPU example](docs/api/preprocess_partitioned_mesh.py) · [Rebuild the reference graph](examples/vehicle_crash/README.md#regenerate-the-graph-from-local-fe-data) |
| [Vehicle training entry point](examples/vehicle_crash/training/run_all.py) | [Python launch and GPU selection](examples/vehicle_crash/training/README.md) · [Fetch or verify the static graph](examples/vehicle_crash/README.md#static-topology) · [Training code map](examples/vehicle_crash/training/README.md#find-the-training-code) · [Monitor progress](examples/vehicle_crash/training/README.md#monitor-and-verify) |
| [Individual training stages](examples/vehicle_crash/training/README.md#run-one-stage-at-a-time) | [1. Spatial autoencoder](examples/vehicle_crash/training/train_stage_1.py) · [2. Temporal predictor](examples/vehicle_crash/training/train_stage_2.py) · [3. Residuals, joint tuning and geometry](examples/vehicle_crash/training/train_stage_3.py) · [YAML files](examples/vehicle_crash/training/config) |
| [GPU configuration](docs/api/models/MezSolver.rst#configure-vehicle-training-on-one-or-more-gpus) | [Check each GPU and NCCL](examples/vehicle_crash/training/README.md#check-your-gpus) · [Adjust batch size, precision and cache placement](examples/vehicle_crash/training/README.md#effective-batch-size) |
| [Download weights and inference code · v3](https://github.com/TSYG-Beijing/MezSolver-review/releases/download/MezSolver_carcrash_test-v3/MezSolver_carcrash.zip) | 1.11 GB ZIP with the shared PhysicsNeMo model, five checkpoints, mesh, topology and a 46.7 km/h sample · [Run the example](examples/vehicle_crash/README.md#run-the-released-model) |
| [Inference from the repository](examples/vehicle_crash/README.md#run-the-released-model) | [Download and extract](examples/vehicle_crash/inference/download_assets.py) · [Verify the release](examples/vehicle_crash/inference/verify_release.py) · [Run inference](examples/vehicle_crash/inference/inference.py) |
| [Shared models](physicsnemo/experimental/models/MezSolver/model.py) | Partitioned autoencoder, trajectory predictor and mesh correction network |
| [Synthetic example](examples/structural_mechanics/MezSolver/README.md) | [Generate data](examples/structural_mechanics/MezSolver/generate_data.py) · [Train all three stages on CPU](examples/structural_mechanics/MezSolver/train.py) · [Evaluate](examples/structural_mechanics/MezSolver/evaluate.py) · [Export](examples/structural_mechanics/MezSolver/export.py) |
| [Vehicle example](examples/vehicle_crash/README.md) | Prepare the 5,055-region mesh, external trajectories and topology |
| [Mesh partitioning](examples/vehicle_crash/vehicle_partition/PARTITIONING.md) | [Compare the automatic and adjusted partitions](examples/vehicle_crash/vehicle_partition/PARTITIONING.md#optional-engineering-adjustments), replay the cabin merge and inspect the vehicle and wheel partitions |
| [Model record](examples/vehicle_crash/MezSolver_carcrash_test.json) | English checkpoint hashes, the original model digest and seven benchmark metrics |

MezSolver in the figures and tables refers to the frozen `MezSolver_carcrash_test` reference. A full vehicle run is still needed to measure the accuracy of the revised training recipe.

## MezSolver Vehicle Crash Case Study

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
For inference with the v3 release and the current installation, pass
`--bundled-model` to `inference.py` to select the verified snapshot.

Keep both example directories for training. The vehicle launcher copies the
[shared training helpers](examples/structural_mechanics/MezSolver/mezsolver_training)
into each run. When upgrading, use a fresh model directory so retired modules
cannot affect source verification. Resume existing runs with their saved
scripts and the matching model version.

```bash
git clone https://github.com/NVIDIA/physicsnemo.git ../physicsnemo-mezsolver
git -C ../physicsnemo-mezsolver checkout f894513090064ca1181f074c5e7a4ce454de4a14
cp -R physicsnemo/experimental/models/MezSolver ../physicsnemo-mezsolver/physicsnemo/experimental/models/
python -m pip install -e ../physicsnemo-mezsolver
GEN=examples/structural_mechanics/MezSolver
python -m pip install -r "$GEN/requirements.txt"
python -m pip install pytest
python -c "from physicsnemo.experimental.models.MezSolver.model import PartitionAutoencoder, TemporalPredictor"
python -c "from physicsnemo.experimental.models.MezSolver.training.trajectory import predict_trajectory"
```

## Run the checks

The tests and API example use synthetic data. The last command recomputes the reference metrics from 360 frame records across 12 test speeds. These checks work without the vehicle trajectories or a GPU.

```bash
python -m pytest -q test/experimental/models/MezSolver "$GEN/tests" examples/vehicle_crash
python docs/api/predict_partitioned_mesh.py
python examples/vehicle_crash/training/run_all.py check
python examples/vehicle_crash/inference/verify_release.py --benchmark docs/benchmarks/yaris-1214
```

To verify the [v3 release](https://github.com/TSYG-Beijing/MezSolver-review/releases/tag/MezSolver_carcrash_test-v3), add `--model /path/to/MezSolver_carcrash_test/model` to the last command. The [shared model checks](examples/vehicle_crash/README.md#check-the-shared-model-and-cpu-prediction) compare the source files and the 30-frame CPU forecast with [the v2 CPU forecast](examples/vehicle_crash/reference/v3_parity.json). The [label conversion check](examples/vehicle_crash/reference/parity.json) covers the original weights. The 12-test benchmark comes from the original evaluation. Full simulation histories are supplied separately.

See [LICENSE.txt](LICENSE.txt) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
