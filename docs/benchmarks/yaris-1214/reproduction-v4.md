# MezSolver v4 vehicle crash reproduction report

**English** · [Simplified Chinese](reproduction-v4.zh-CN.md) · [Home](../../../README.md) · [Inference guide](../../../examples/vehicle_crash/README.md) · [Training guide](../../../examples/vehicle_crash/training/README.md) · [v4 weights](https://github.com/TSYG-Beijing/MezSolver-review/releases/tag/MezSolver_carcrash_test-v4)

On 17 December 2026, training from random initialization on eight H100 GPUs took **1 h 56 min 38 s** through export and validation. The selected model reached **4.2101 mm validation position RMSE** and **3.9380 mm test position RMSE**. Compared with the v3 reference on the same test split, v4 reduced position RMSE by 0.0098 mm (0.25%) and increased displacement magnitude RMSE by 0.0071 mm (0.27%).

## Validation and test results

The [fixed finite element mesh](../../../examples/vehicle_crash/vehicle_partition/README.md) has 1,488,757 nodes in 5,055 regions. We split whole trajectories into 92 for training, 12 for validation and 12 for testing. Only validation results informed checkpoint selection. We then loaded the frozen ensemble and scored both splits with the same procedure. For each speed, the model observed the initial state and predicted the complete trajectory from 5 to 150 ms in 5 ms increments before the evaluation read the future finite element responses.

| v4 metric | Validation | Test |
| --- | ---: | ---: |
| Impact speed | 41.3–59.7 km/h | 40.2–59.8 km/h |
| Trajectories / predicted frames | 12 / 360 | 12 / 360 |
| Valid node–frame pairs | 535,913,281 | 535,915,751 |
| Displacement magnitude RMSE | 2.7948 mm | 2.6121 mm |
| Mean relative L2, magnitude | 0.4820% | 0.4661% |
| 3D position RMSE | 4.2101 mm | 3.9380 mm |
| Mean relative L2, position | 0.1644% | 0.1532% |
| Mean relative L2, displacement vector | 0.7634% | 0.7259% |
| Pooled relative L2, displacement vector | 0.9223% | 0.8662% |
| Position RMSE at 150 ms | 6.8678 mm | 6.3063 mm |

The two splits contain different speeds. The lower test RMSE alone cannot establish whether the model overfits. Each test speed lies within 0.2 km/h of a training speed, and this test set has been used for development comparisons. These results measure **speed interpolation on one vehicle mesh over 150 ms**. Other vehicles, different meshes, speeds outside the training range and longer forecasts need separate evaluations.

### Comparison with earlier runs

All entries are RMSE in millimeters. Position refers to the 3D Euclidean error. Magnitude refers to the error in the length of the displacement vector.

| Run | Validation position | Test magnitude | Test position | Test position at 150 ms |
| --- | ---: | ---: | ---: | ---: |
| v3 reference | 4.2158 | 2.6050 | 3.9478 | 6.3350 |
| Earlier two-GPU run | 4.2182 | 2.6187 | 3.9450 | 6.3231 |
| v4 on eight GPUs | 4.2101 | 2.6121 | 3.9380 | 6.3063 |

The [v3 release](https://github.com/TSYG-Beijing/MezSolver-review/releases/tag/MezSolver_carcrash_test-v3) preserves the original model's independent validation record from before the English label conversion. We recomputed its test metrics from the archived frame statistics. The [multi-model comparison](README.en.md) uses this v3 reference. The two-GPU result comes from a separate training run with an earlier revision. We evaluated both retrained models on the same test trajectories and checked the valid node counts and reference energies at every frame.

v4 reduced position RMSE at 7 of 12 test speeds and magnitude RMSE at 5 of 12. Dropping one speed at a time and recomputing the errors on the other 11 gave v4 minus v3 differences of −0.0165 to −0.0016 mm for position and −0.0010 to +0.0176 mm for magnitude. The sign of the magnitude change depends on which speed is omitted. This check measures sensitivity to test speeds. Variation across random seeds remains unmeasured.

### Validation by impact speed

Speeds are displayed to one decimal place. Each row covers 30 predicted frames, except for the column at 150 ms.

| km/h | Magnitude RMSE (mm) | Position RMSE (mm) | Mean relative L2, position | Position RMSE at 150 ms (mm) |
| ---: | ---: | ---: | ---: | ---: |
| 41.3 | 2.2240 | 4.2178 | 0.1665% | 6.3731 |
| 42.7 | 1.5209 | 2.6859 | 0.1090% | 4.0929 |
| 44.9 | 1.3985 | 2.5077 | 0.0997% | 4.4044 |
| 46.7 | 3.0402 | 4.7116 | 0.1873% | 8.1711 |
| 47.9 | 3.2897 | 4.5312 | 0.1873% | 6.0609 |
| 48.9 | 1.7474 | 2.5763 | 0.1028% | 4.7171 |
| 51.6 | 1.6733 | 3.1795 | 0.1324% | 4.8297 |
| 52.4 | 1.9191 | 3.5556 | 0.1497% | 5.1407 |
| 54.1 | 5.0232 | 6.8156 | 0.2680% | 12.8637 |
| 55.7 | 2.1944 | 3.5322 | 0.1453% | 6.2779 |
| 57.1 | 3.6091 | 4.6814 | 0.1972% | 6.4243 |
| 59.7 | 3.4410 | 5.3330 | 0.2279% | 8.2206 |

### Test by impact speed

All errors are in millimeters. The last column subtracts the v3 position RMSE from the v4 position RMSE before rounding. Negative values indicate lower error with v4.

| km/h | v4 magnitude | v4 position | v4 position at 150 ms | v3 position | Change in position RMSE |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 40.2 | 2.3464 | 3.9873 | 6.7561 | 4.0445 | -0.0573 |
| 42.9 | 1.4840 | 2.8689 | 4.3845 | 2.8241 | +0.0448 |
| 44.8 | 3.2784 | 3.9621 | 6.8411 | 3.9403 | +0.0218 |
| 46.0 | 1.1025 | 2.2752 | 3.8094 | 2.2865 | -0.0113 |
| 47.8 | 4.1660 | 6.4274 | 9.7970 | 6.4158 | +0.0116 |
| 50.2 | 1.4880 | 2.6733 | 3.9200 | 2.6686 | +0.0047 |
| 50.5 | 1.8783 | 2.7608 | 4.8607 | 2.8098 | -0.0490 |
| 52.9 | 2.0813 | 3.7058 | 6.5639 | 3.7082 | -0.0024 |
| 53.5 | 2.0188 | 3.1178 | 5.2672 | 3.1386 | -0.0208 |
| 54.9 | 3.0726 | 4.2229 | 7.7401 | 4.2544 | -0.0315 |
| 57.6 | 2.7855 | 4.2776 | 6.4252 | 4.3689 | -0.0913 |
| 59.8 | 3.6740 | 5.0422 | 6.6378 | 4.9965 | +0.0458 |

The largest reduction in position RMSE occurred at 57.6 km/h (0.0913 mm). The largest increase occurred at 59.8 km/h (0.0458 mm). The lowest and highest v4 position RMSE values occurred at 46.0 and 47.8 km/h, respectively.

### Error over time

![Displacement magnitude and position RMSE over 150 ms on the validation and test sets](figures/v4-error-evolution.png)

Each row pools valid nodes across 12 trajectories at the indicated time. All entries after the time column are RMSE in millimeters.

| Time (ms) | Validation magnitude | Validation position | Test magnitude | Test position |
| ---: | ---: | ---: | ---: | ---: |
| 5 | 0.1063 | 0.1564 | 0.1154 | 0.1648 |
| 25 | 0.6123 | 0.9839 | 0.6258 | 0.9405 |
| 50 | 1.7241 | 2.7537 | 1.4950 | 2.4460 |
| 75 | 2.4957 | 3.9778 | 2.4437 | 3.7699 |
| 100 | 3.1373 | 4.6570 | 3.0501 | 4.4943 |
| 125 | 3.9317 | 5.7642 | 3.5844 | 5.3684 |
| 150 | 4.5702 | 6.8678 | 4.2329 | 6.3063 |

## How to recompute the metrics

Run this command from the repository root with Python 3.11 or later. It checks both frame tables and recomputes seven metrics for each split using only the standard library.

```bash
python examples/vehicle_crash/inference/verify_release.py --benchmark docs/benchmarks/yaris-1214/metrics-v4
```

The [validation CSV](metrics-v4/validation.csv) and [test CSV](metrics-v4/test.csv) each contain 360 rows, one per speed and time. Scoring excludes the initial frame, 86 fixed barrier nodes and any nodes marked invalid at that frame. For a subset of rows, sum the squared errors and node counts before taking the square root. This avoids averaging RMSE values from different speeds or times.

| Quantity | Calculation |
| --- | --- |
| Magnitude RMSE | `sqrt(sum(mag_sse_mm2) / sum(valid_nodes))` |
| Position RMSE | `sqrt(sum(u_sse_mm2) / sum(valid_nodes))` |
| Position RMSE at 150 ms | Apply the position formula to rows with `ms` equal to 150. |
| Mean relative L2, magnitude | `100 * mean(sqrt(mag_sse_mm2 / u_energy_mm2))` |
| Mean relative L2, position | `100 * mean(sqrt(u_sse_mm2 / pos_energy_mm2))` |
| Mean relative L2, displacement vector | `100 * mean(sqrt(u_sse_mm2 / u_energy_mm2))` |
| Pooled relative L2, displacement vector | `100 * sqrt(sum(u_sse_mm2) / sum(u_energy_mm2))` |

The initial coordinates cancel when subtracting predicted and reference positions. Thus position RMSE uses the squared displacement vector error per node, with no division by three. The denominator for relative position error uses deformed coordinates and depends on the coordinate origin. For deformation accuracy, also examine the relative displacement vector error. Each mean relative L2 gives equal weight to every frame.

## Training and checkpoint selection

The [training revision](https://github.com/TSYG-Beijing/MezSolver-review/commit/08b4db30553e503a8c8c2db022bad7ac87ad1b9b) ran on Linux with eight H100 80 GB GPUs, PyTorch 2.13.0, CUDA 13.0 and Mamba 2.2.6.post3. The run used seed `20261214`, BF16, automatic cache placement, a global batch size of eight for stages 1 and 2, and no encoder activation checkpointing. It reused the precomputed partition and graph.

| Phase | Work completed | Selected checkpoint | Elapsed time |
| --- | --- | --- | ---: |
| 1. Spatial autoencoder | 120 epochs, 3,840 updates | Epoch 120 | 1 h 02 min 04 s |
| 2. Temporal evolution | 10,000 updates | Update 9,600 | 36 min 32 s |
| 3. Residuals and geometry | Three branches, six joint epochs and 20 geometry epochs, including export and verification | Joint epoch 6 and geometry epoch 14 | 17 min 24 s |
| Other | Kernel and communication checks, startup and shutdown | — | 38 s |
| **Total** | **Launch through verified export** | | **1 h 56 min 38 s** |

Stage 1 overlapped 117 seconds of data preparation with training. Stage 2 spent 173 seconds caching regional latent states for the training and validation trajectories, allowing 10,000 updates without repeated spatial encoding. The launcher time excludes host preflight, subsequent independent evaluations and backups.

![Validation curves and selected checkpoints for spatial, temporal and geometry training](figures/v4-training.png)

The first two vertical axes use a logarithmic scale. The middle panel tracks a subset of validation nodes during temporal training. The final vehicle RMSE covers all valid vehicle nodes.

### Why v4 uses `joint_qs3`

v3 and v4 are inference release numbers for the same architecture. Within stage 3, each residual branch first fits a spatial autoencoder. At `s2` it freezes this autoencoder while training the temporal module. At `s3` it refines both at lower learning rates. The `q` prefix indicates symmetric INT8 quantization of branch state tensors. The `joint` prefix indicates subsequent fine-tuning of 24 spatial decoders across three branches, with the temporal modules and quantized states held fixed. v3 uses `joint_qs2`.

| Before geometry correction | Validation position RMSE (mm) | Weighted score |
| --- | ---: | ---: |
| `qs2` | 4.224933 | 1.000000 |
| `qs3` | 4.240810 | 0.988586 |
| `joint_qs3` | 4.238472 | 0.975344 |

All three candidates met the 4.245949 mm validation position RMSE limit. The [score](../../../examples/vehicle_crash/training/geometry/train_geo.py) normalizes errors to `qs2` and weights whole-vehicle nodal error at 40%, shared-node error in selected components at 25% and geometric errors at 35%. Lower scores are better. The [selection procedure](../../../examples/vehicle_crash/training/engine/select_candidates.py) first chose `qs3` for joint fine-tuning, then compared `joint_qs3` against both original candidates. The latter comparison selected `joint_qs3` for geometry correction.

### Effect of geometry correction

These validation results compare the same ensemble before and after correction. The [geometry metrics](../../../examples/vehicle_crash/training/geometry/loss_geo.py) capture changes in edge length, displacement gradients, adjacent face orientations and shared-node consistency. The normal metric measures both relative orientation and common tilt. The shared-node metric compares the central error with the mean error of valid neighbors.

| Validation metric | Before | After | Change |
| --- | ---: | ---: | ---: |
| 3D position RMSE (mm) | 4.23847 | 4.21009 | -0.67% |
| Deformed edge length RMSE (mm) | 0.39937 | 0.22409 | -43.89% |
| Directional displacement gradient RMSE | 0.09550 | 0.05951 | -37.68% |
| Adjacent face normal error | 0.11028 | 0.06768 | -38.63% |
| Shared node error relative to neighbors (mm) | 0.66271 | 0.43883 | -33.78% |

## Training and inference efficiency

- **Memory.** Peak sampled device use was 34.58 GB, including other allocations. Each GPU had 71,301 samples with a maximum sampling gap of 5.202 s. The allocator reported no out-of-memory events. Sampling can miss brief peaks, so this measurement cannot establish a minimum memory requirement.
- **Two-GPU comparison.** The earlier run at `898f129` used two H100 80 GB GPUs with a 48 GB memory limit, host caching and encoder activation checkpointing. Active training took 6 h 20 min 57 s. A storage interruption extended wall time to 16 h 01 min 07 s. The identical epoch counts produced 8,280 joint and 27,600 geometry updates on two GPUs versus 2,070 and 6,900 on eight. These differences preclude attributing the timing ratio solely to GPU count. Physical 48 GB cards remain untested.
- **Inference.** One H100 took 114.8 s for all 12 test trajectories after loading the frozen model, averaging **9.57 s per 30-frame trajectory** with a median of 9.31 s. Timing includes warm-up on the first trajectory and transfer to the host. The full evaluation took 265 s including loading, integrity checks, reference reads and scoring.

## Reproducibility checks

The run passed 39 checks. A fresh process loaded the export and checked 390 validation metrics. When the validation split was scored again using the same procedure as the test split, its overall position RMSE differed from the post-training check by 0.0000016 mm.

In the original release check on the **46.7 km/h public validation sample**, CPU and default CUDA inference returned finite displacements for 30 frames in the same node order. The RMS distance between their predictions was 0.002492 mm, with a maximum nodal distance of 0.2862 mm. The public CUDA prediction and the independent validation prediction differed by 0.000414 mm RMS. Each achieved 4.7116 mm position RMSE against the finite element response. A repeat with the same validation settings reproduced all 30 frame hashes.

### Deterministic CUDA inference

For [PhysicsNeMo fork revision `fd67d5b818e7`](https://github.com/TSYG-Beijing/physicsnemo/commit/fd67d5b818e70e10f8b7d730bacfdb6f9a0cdd41), we ran fresh forecasts of the 46.7 km/h sample and recomputed the seven metrics per split from **720 archived frame records**. An earlier revision had regenerated all 24 validation and test trajectories from frame zero and matched all 720 archived frame digests and scores.

The [repository runner](../../../examples/vehicle_crash/inference/inference.py) loads the frozen model from the v4 archive. With `--deterministic`, two separate processes on one H100 produced byte-identical NPZ files. The four-thread CPU run matched the archived CPU file byte for byte. The H100 used Linux, PyTorch 2.13.0, CUDA 13.0 and Mamba 2.2.6.post3.

Six of the 30 model source files in the fork differ from the frozen snapshot. They include changes to input validation, time scaling and mesh preprocessing. We separately loaded the same weights into the fork's model classes and traced 148 calls to the fused Mamba scan. All **133,988,130 displacement components** matched the deterministic output of the frozen model on that H100.

| Prediction pair | Nodal RMSE (mm) | Maximum nodal distance (mm) | Pooled relative L2 (ratio) |
| --- | ---: | ---: | ---: |
| Two deterministic runs on the same H100 | 0 | 0 | 0 |
| Fork and frozen model on the same H100 | 0 | 0 | 0 |
| Deterministic H100 and four-thread CPU reference | 0.002477 | 0.286175 | 5.8713 × 10⁻⁶ |

These distances compare forecasts across all 44,662,710 node–frame pairs, including fixed nodes. The largest CPU–GPU difference occurred at 80 ms. The finite element accuracy metrics above use the valid-node mask for each frame.

Use the [CUDA instructions](../../../examples/vehicle_crash/README.md#forecast-on-a-cuda-gpu) to generate two forecasts. The [verifier](../../../examples/vehicle_crash/README.md#check-the-shared-model-and-cpu-prediction) accepts `--prediction-device cuda-deterministic` for the [pinned H100 hashes](../../../examples/vehicle_crash/reference/v4_parity.json). Bitwise agreement can depend on the hardware, libraries and kernels. For a numerical comparison, pass two separate files with `--comparison-mode numerical`. Both the RMSE and maximum distance must meet their limits. The defaults of 0.005 mm and 0.5 mm apply to this sample.

The model and vehicle regression suite passed 582 tests on Windows CPU, with two CUDA tests skipped, and 584 tests on Linux H100, with no skips. Both runs passed 130 subtests each.

### Release artifacts

[Run the public sample](../../../examples/vehicle_crash/README.md) using the [v4 archive](https://github.com/TSYG-Beijing/MezSolver-review/releases/tag/MezSolver_carcrash_test-v4). Its five matching checkpoints comprise `backbone.pt`, `fullAqs3.pt`, `fullBqs3.pt`, `fullCqs3.pt` and `geometry.pt`.

| Artifact | SHA-256 |
| --- | --- |
| `MezSolver_carcrash.zip` | `bb5d5571b9c3f6553d77902482776e95979348cfb420c933f9595d0955f20010` |
| `model/model.json` | `42eb207b2a1403caf290fb6ff216d1827cc7ac474df19627070649a2818a662a` |

The archive provides one initial state. The CSV files support recomputation of the reported metrics. Retraining and independent scoring require external HDF5 trajectories, validity masks and element activity data. Building the historical partition from the raw mesh also requires the engineering adjustments in `regularized.npz` and complete face data for the graph. Distributed training may produce different weights even with the same seed.
