# MezSolver Vehicle Crash Case Study

**MezSolver achieved a full-vehicle RMSE of 2.605 mm for displacement magnitude and 3.948 mm for 3D position.** Compared with GeoTransolver, these errors were **66.67%** and **56.33%** lower, respectively. MezSolver recorded the lowest errors on both metrics at all 12 test speeds.

[Repository home](../../../README.md) · [Data split](../../../examples/vehicle_crash/vehicle_partition/manifest.json) · [Overall CSV](overall.csv) · [By speed CSV](cases.csv) · [By frame CSV](frames.csv)

## 1. Errors for the full vehicle

All models used the same finite element (FE) mesh and the same training, validation and test split. Test speeds covered the 40–60 km/h range. Figures and tables show speeds to one decimal place. Errors use the original data. From the initial state at each speed, each model predicted the response over 5–150 ms at 5 ms intervals. Each model was evaluated over 360 frames and 535,915,751 valid node-frame pairs. Lower is better. Bold marks the lowest value in each column.

| Model | Displacement<br>magnitude<br>RMSE (mm) | Magnitude<br>mean relative<br>L2 (%) | Position<br>RMSE (mm) | Position<br>mean relative<br>L2 (%) | Displacement vector<br>mean relative<br>L2 (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| MezSolver | **2.605** | **0.4649** | **3.948** | **0.1536** | **0.7278** |
| GeoTransolver | 7.816 | 1.9267 | 9.039 | 0.4067 | 2.2026 |
| HMGN | 41.551 | 8.8930 | 56.067 | 2.4753 | 12.0940 |
| GNN + Temporal | 85.864 | 17.6821 | 98.990 | 4.2522 | 20.7116 |

### Displacement magnitude / position RMSE by test case

| Speed (km/h) | MezSolver | GeoTransolver | HMGN | GNN + Temporal |
| --- | ---: | ---: | ---: | ---: |
| 40.2 | **2.338** / **4.045** | 6.907 / 8.422 | 37.397 / 50.371 | 91.005 / 101.465 |
| 42.9 | **1.443** / **2.824** | 6.982 / 8.105 | 36.776 / 50.919 | 81.882 / 93.217 |
| 44.8 | **3.248** / **3.940** | 6.928 / 7.947 | 38.083 / 52.884 | 79.152 / 91.231 |
| 46.0 | **1.099** / **2.286** | 6.775 / 7.756 | 39.571 / 54.236 | 75.596 / 89.106 |
| 47.8 | **4.106** / **6.416** | 8.465 / 10.170 | 40.552 / 55.777 | 73.986 / 88.158 |
| 50.2 | **1.497** / **2.669** | 6.905 / 7.965 | 41.743 / 56.788 | 72.688 / 87.281 |
| 50.5 | **1.920** / **2.810** | 7.243 / 8.189 | 41.458 / 56.571 | 72.644 / 87.855 |
| 52.9 | **2.084** / **3.708** | 7.824 / 8.981 | 41.781 / 56.898 | 79.838 / 95.638 |
| 53.5 | **2.053** / **3.139** | 7.817 / 8.880 | 42.271 / 57.476 | 82.857 / 98.197 |
| 54.9 | **3.045** / **4.254** | 8.245 / 9.503 | 43.126 / 57.878 | 90.740 / 104.716 |
| 57.6 | **2.884** / **4.369** | 9.397 / 10.715 | 44.291 / 58.488 | 101.716 / 113.079 |
| 59.8 | **3.632** / **4.996** | 9.604 / 11.046 | 49.913 / 63.294 | 116.841 / 129.191 |

At 57.6 km/h, MezSolver’s displacement magnitude and position RMSEs were 69.31% and 59.23% lower than GeoTransolver’s, respectively. MezSolver’s position RMSE peaked at 47.8 km/h, reaching 6.416 mm. At the highest test speed of 59.8 km/h, it was 4.996 mm. Error did not increase monotonically with speed.

### Error evolution over time

The table gives position RMSE in mm pooled over each time window. The last row uses only the final frame at all 12 speeds. The plots use logarithmic vertical axes to show errors of different orders of magnitude.

| Time window | MezSolver | GeoTransolver | HMGN | GNN + Temporal |
| --- | ---: | ---: | ---: | ---: |
| 5–50 ms | **1.386** | 6.852 | 36.440 | 62.576 |
| 55–100 ms | **3.784** | 10.071 | 65.919 | 117.986 |
| 105–150 ms | **5.524** | 9.837 | 61.298 | 107.520 |
| 150 ms | **6.335** | 11.325 | 57.325 | 119.286 |

![Error evolution over time for displacement magnitude, position, hood position and pitch](figures/errors-vs-time-en.png)

| Model | Mean point<br>distance (mm) | Mean per-frame<br>P95 (mm) | Above 10 mm<br>(%) | Above 20 mm<br>(%) | Second time<br>difference (mm) | Max. point<br>distance (mm) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MezSolver | **2.517** | **5.448** | **2.080** | **0.334** | **1.519** | **393.10** |
| GeoTransolver | 6.706 | 17.137 | 18.524 | 3.753 | 4.673 | 2382.30 |
| HMGN | 30.491 | 77.016 | 71.968 | 47.860 | 4.545 | 2300.81 |
| GNN + Temporal | 75.725 | 148.651 | 92.935 | 84.023 | 38.568 | 2474.60 |

Position error exceeded 10 mm for 2.080% of valid node-frame pairs with MezSolver and 18.524% with GeoTransolver. MezSolver’s error in the second time difference was 67.50% lower, indicating that displacement changes over three consecutive frames tracked the FE reference more closely. Its largest point error still reached 393.10 mm at 44.8 km/h and 105 ms.

## 2. Full-vehicle 3D contour maps

Both sets of maps show the final frame at **150 ms** with the same orthographic view, focal point and camera scale. The full vehicle maps compare the FE reference, MezSolver and GeoTransolver. The full vehicle tables and hood time histories cover all four models.

- **Displacement magnitude maps** show each model’s own 3D geometry at a deformation scale of 1 and a linear color scale of 0–1,000 mm. The annotations give position RMSE for the full vehicle.
- **Displacement magnitude error** is the predicted length minus the FE length. **Position errors** subtract the FE coordinate from its prediction separately along X, Y and Z. Blue indicates negative values, gray zero and red positive values. Full-vehicle maps use a symmetric coolwarm scale of ±100 mm with `asinh(error / 4 mm)` mapping.
- Only triangles with three valid vertices are drawn. Errors use the deformed FE surface. Bias averages the signed differences over all valid nodes, so opposite signs can cancel. RMSE still uses squared errors.

### 46.0 km/h · 150 ms

Over all 30 frames, MezSolver’s position RMSE for the full vehicle was 2.286 mm. It reached 3.856 mm in the final frame. GeoTransolver’s corresponding values were 7.756 mm and 10.351 mm. At 150 ms, the mean displacement magnitude errors were +0.022 mm for MezSolver and −3.872 mm for GeoTransolver.

![46.0 km/h · 150 ms · Full vehicle 3D displacement magnitude maps for FE, MezSolver and GeoTransolver](figures/46.0-kmh-150ms.png)

![46.0 km/h · 150 ms · Signed displacement magnitude error](figures/46.0-kmh-150ms-mag-error.png)

![46.0 km/h · 150 ms · Signed X, Y and Z position errors](figures/46.0-kmh-150ms-error.png)

### 57.6 km/h · 150 ms

**At 57.6 km/h, MezSolver had the lowest displacement magnitude and 3D position RMSEs in all 30 frames.** Its final-frame errors were 3.973 mm and 6.580 mm, respectively, compared with 8.248 mm and 10.552 mm for GeoTransolver. Mean displacement magnitude errors at 150 ms were +2.651 mm and −1.719 mm, respectively.

![57.6 km/h · 150 ms · Full vehicle 3D displacement magnitude maps for FE, MezSolver and GeoTransolver](figures/57.6-kmh-150ms.png)

![57.6 km/h · 150 ms · Signed displacement magnitude error](figures/57.6-kmh-150ms-mag-error.png)

![57.6 km/h · 150 ms · Signed X, Y and Z position errors](figures/57.6-kmh-150ms-error.png)

### Longitudinal half-section at 46.0 km/h

[Play the full vehicle, half-section and front end for FE and MezSolver](figures/46.0-kmh-crash.gif)

We cut the initial mesh along the longitudinal center plane (Y = 0) and retained the driver’s side. The cut follows the material as it moves. Compare front compartment crush and the positions of the steering wheel and front seat. The columns show FE, MezSolver and GeoTransolver at true scale from a fixed viewpoint. The snapshots at 35, 75 and 150 ms share a 0–1,250 mm displacement magnitude scale.

![Driver-side longitudinal half-section at 46.0 km/h for FE, MezSolver and GeoTransolver at 35, 75 and 150 ms](figures/46.0-kmh-half-section.png)

The table reports 3D position RMSE over all valid original nodes with initial Y ≥ 0, including interior nodes. We excluded the barrier and points introduced by the cut. Color represents displacement magnitude. The table measures how far the predicted positions are from FE in 3D.

| Time (ms) | Valid nodes | MezSolver (mm) | GeoTransolver (mm) |
| ---: | ---: | ---: | ---: |
| 35 | 744,175 | **1.071** | 6.484 |
| 75 | 744,175 | **2.125** | 8.433 |
| 150 | 744,173 | **3.520** | 10.134 |

Across 22,325,240 valid node-frame pairs at 30 prediction times, half-vehicle position RMSE was **2.219 mm** for MezSolver and **7.777 mm** for GeoTransolver. MezSolver had the lower RMSE at every time step. [Half-vehicle results by frame](half-section.csv)

### Frame-by-frame errors and directional components at both speeds

The table compares raw predictions from all four models over 30 frames. The plots show the two models with the lowest position RMSE for the full vehicle. At 46.0 km/h and 57.6 km/h, there were 44,659,980 and 44,659,184 valid node-frame pairs, respectively. Bold marks the smallest error at each speed. Signed biases are compared by absolute value.

| Speed<br>(km/h) | Model | Magnitude<br>RMSE (mm) | Magnitude<br>relative L2 (%) | Position<br>RMSE (mm) | Position<br>relative L2 (%) | Displacement<br>vector<br>relative L2 (%) | Magnitude<br>signed bias<br>(mm) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 46.0 | MezSolver | **1.099** | **0.2414** | **2.286** | **0.0912** | **0.4838** | **0.040** |
| 46.0 | GeoTransolver | 6.775 | 1.8916 | 7.756 | 0.3479 | 2.1334 | 0.309 |
| 46.0 | HMGN | 39.571 | 9.1953 | 54.236 | 2.3576 | 12.6394 | -7.195 |
| 46.0 | GNN + Temporal | 75.596 | 17.6622 | 89.106 | 3.7961 | 20.7988 | 14.530 |
| 57.6 | MezSolver | **2.884** | **0.4651** | **4.369** | **0.1801** | **0.7145** | **1.394** |
| 57.6 | GeoTransolver | 9.397 | 1.9611 | 10.715 | 0.4953 | 2.2224 | 3.894 |
| 57.6 | HMGN | 44.291 | 8.2698 | 58.488 | 2.6589 | 11.0069 | -5.526 |
| 57.6 | GNN + Temporal | 101.716 | 17.2466 | 113.079 | 4.9560 | 19.7751 | -51.998 |

Signed bias averages the difference between predicted and FE displacement magnitudes over valid node-frame pairs. Positive values indicate overprediction. At 57.6 km/h, MezSolver overpredicted by 1.394 mm on average and GeoTransolver by 3.894 mm. All three relative L2 columns report the mean of the frame-by-frame percentages.

![46.0 km/h and 57.6 km/h · Displacement magnitude error, position error and P95 by frame](figures/focus-errors.png)

Each speed has 30 frames. Across all four models, MezSolver had the lowest displacement magnitude and position RMSEs in each of the 60 frames. Frame RMSE pools all valid nodes, so large local errors can still occur.

#### Errors by axis and point distance percentiles

All lengths below are in mm. X, Y and Z give the RMSE along each axis. The square root of the sum of their squares equals position RMSE. The table pools point distances over all 30 frames at each speed before computing percentiles. The plot above calculates P95 separately for each frame.

| Speed<br>(km/h) | Model | X RMSE | Y RMSE | Z RMSE | Mean point<br>distance | P50 | P95 | P99 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 46.0 | MezSolver | **1.193** | **1.549** | **1.185** | **1.464** | **0.968** | **4.407** | **7.613** |
| 46.0 | GeoTransolver | 6.955 | 2.169 | 2.661 | 5.738 | 4.297 | 15.456 | 25.744 |
| 46.0 | HMGN | 40.710 | 9.278 | 34.615 | 27.098 | 16.167 | 75.754 | 241.297 |
| 46.0 | GNN + Temporal | 77.015 | 14.370 | 42.451 | 65.834 | 51.156 | 156.906 | 289.544 |
| 57.6 | MezSolver | **2.972** | **2.333** | **2.193** | **2.919** | **2.241** | **8.046** | **15.622** |
| 57.6 | GeoTransolver | 9.550 | 3.001 | 3.822 | 8.331 | 6.689 | 21.247 | 33.013 |
| 57.6 | HMGN | 44.784 | 12.747 | 35.394 | 34.662 | 23.440 | 99.109 | 231.656 |
| 57.6 | GNN + Temporal | 101.807 | 15.851 | 46.593 | 89.281 | 78.676 | 195.738 | 339.200 |

At 57.6 km/h, MezSolver’s X, Y and Z RMSEs were 68.87%, 22.27% and 42.63% lower than GeoTransolver’s, respectively. Its P95 was 8.046 mm, meaning that about 95% of valid node-frame pairs at this speed had a position error at or below that value.

#### Threshold exceedances and extreme values

| Speed<br>(km/h) | Model | Above 10 mm<br>(%) | Above 20 mm<br>(%) | P99.9<br>(mm) | Max. point<br>distance (mm) | Time of<br>maximum (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 46.0 | MezSolver | **0.444** | **0.062** | **16.801** | **74.158** | 105 |
| 46.0 | GeoTransolver | 13.503 | 2.389 | 43.785 | 1790.788 | 150 |
| 46.0 | HMGN | 68.255 | 40.897 | 572.840 | 1713.088 | 150 |
| 46.0 | GNN + Temporal | 92.626 | 81.992 | 582.676 | 1902.716 | 150 |
| 57.6 | MezSolver | **3.213** | **0.415** | **26.924** | **145.802** | 120 |
| 57.6 | GeoTransolver | 27.736 | 5.953 | 51.049 | 2280.834 | 150 |
| 57.6 | HMGN | 77.113 | 56.417 | 544.704 | 2193.961 | 150 |
| 57.6 | GNN + Temporal | 93.281 | 85.967 | 550.402 | 2384.938 | 150 |

At 57.6 km/h, point distance exceeded 20 mm for 0.415% of valid node-frame pairs with MezSolver and 5.953% with GeoTransolver. MezSolver’s maximum point distance was 145.802 mm at 120 ms. GeoTransolver’s maximum of 2,280.834 mm occurred at a node off the surface in the final frame. The maximum on the visible surface was 92.564 mm.

[Full trajectory and final frame by speed](focus-errors.csv) · [Frame-by-frame errors for all four models](focus-time.csv)

### From the full vehicle to the hood outer panel

The first three error columns give 3D position RMSE. The centerline column gives RMSE between corresponding points in the XZ plane. The last two columns show each model’s predictions with their original signs.

| Speed<br>(km/h) | Model | Full vehicle<br>30 frames<br>(mm) | Full vehicle<br>final frame<br>(mm) | Outer panel<br>final frame<br>(mm) | Centerline<br>final frame<br>(mm) | Final change<br>in angle (°) | Final mean<br>vertical<br>displacement (mm) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 46.0 | MezSolver | **2.286** | **3.856** | **10.476** | **7.643** | -10.788 | 92.93 |
| 46.0 | GeoTransolver | 7.756 | 10.351 | 16.083 | 11.449 | -10.671 | 91.29 |
| 46.0 | HMGN | 54.236 | 61.411 | 144.919 | 135.727 | -9.375 | -25.81 |
| 46.0 | GNN + Temporal | 89.106 | 141.965 | 157.182 | 133.417 | -15.344 | -1.93 |
| 57.6 | MezSolver | **4.369** | **6.580** | **8.709** | **4.298** | -11.093 | 112.06 |
| 57.6 | GeoTransolver | 10.715 | 10.552 | 16.973 | 9.167 | -10.447 | 109.72 |
| 57.6 | HMGN | 58.488 | 51.274 | 161.211 | 152.307 | -12.233 | -25.17 |
| 57.6 | GNN + Temporal | 113.079 | 78.996 | 184.788 | 169.427 | -13.852 | -1.83 |

At 150 ms, the FE results at 46.0 km/h showed an angle change of −10.137° and a mean vertical displacement of 89.62 mm. At 57.6 km/h, the corresponding values were −10.868° and 109.23 mm. At 46.0 km/h, HMGN’s angle change was close to the reference, yet its mean vertical displacement of −25.81 mm indicated that the panel moved in the opposite direction. Comparing the angle alone would miss this discrepancy.

## 3. Hood deformation and local continuity

The hood outer panel, PID 2000190 (`1_hood`), has 6,690 nodes. Unless a figure or table specifies the final frame, errors cover all 12 cases and 360 frames. Length and angle errors are RMSEs. Relative L2 error is the mean of the framewise values.

| Model | 3D position<br>mm | Displacement<br>magnitude<br>mm | Relative vector<br>L2 error<br>% | Centroid<br>mm | Centered<br>shape<br>mm | XZ centerline<br>mm | Pitch change<br>° |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MezSolver | **9.484** | **6.463** | **2.492** | **5.703** | **7.578** | **7.503** | **0.495** |
| GeoTransolver | 14.967 | 11.804 | 4.815 | 7.972 | 12.667 | 13.129 | 0.715 |
| HMGN | 140.259 | 62.805 | 40.957 | 125.478 | 62.671 | 132.569 | 3.027 |
| GNN + Temporal | 146.158 | 93.588 | 43.032 | 117.950 | 86.313 | 122.858 | 8.990 |

Compared with GeoTransolver, MezSolver reduced the hood outer panel’s position error by **36.64%**, shape error after removing centroid translation by **40.18%**, centerline profile error by **42.85%**, and error in overall pitch change by **30.74%**. Centering preserves rotation and bending.

### Front bumper beam and hood deformation

The maps show 150 ms at 46.0 km/h on the left and 57.6 km/h on the right. All views of each part share the same orthographic camera and show deformation at true scale. FE is the finite element reference.

- We evaluate the entire **front bumper beam** (PID 2000132), excluding the fascia. We use 2,914 valid nodes for displacement and 5,408 shared mesh edges for dihedral angles.
- The **hood** maps cover the entire outer panel (PID 2000190), with 6,690 nodes and 13,041 triangles. They show each predicted shape colored by displacement magnitude.
- **Beam bending.** The angle change maps show the amount of bending from the initial state. The error maps subtract the FE angle change from the predicted change on each edge. Colors saturate at ±30°. Statistics use the full values.

#### Front bumper beam displacement magnitude

![Front bumper beam displacement magnitude at 46.0 km/h and 57.6 km/h on a linear scale from 0 to 90 mm](figures/beam-displacement.png)

The beam map uses a linear 0–90 mm scale and includes all 5,521 triangular faces. At 46.0 km/h and 57.6 km/h, MezSolver’s displacement magnitude RMSE was **1.276 mm and 1.971 mm**, respectively. At 57.6 km/h, the beam’s 3D position RMSE was 3.182 mm for MezSolver and 15.108 mm for GeoTransolver.

#### Local dihedral angles on the front bumper beam

![Front bumper beam dihedral angle changes at 46.0 km/h and 57.6 km/h for FE and both models](figures/beam-angles.png)

At 46.0 km/h, the beam’s FE RMS angle change was 3.012°. At 57.6 km/h, it rose to 3.701°. GeoTransolver predicted changes above 30° on 5.492% and 9.116% of shared edges, respectively. No edge exceeded 30° in FE or MezSolver at either speed. The angle map omits one node with no valid incident edge and its two adjacent triangular faces.

**Beam dihedral angle errors at 150 ms**

| Speed (km/h) | Model | Predicted RMS<br>angle change | Mean absolute<br>error | RMSE |
| --- | --- | ---: | ---: | ---: |
| 46.0 | MezSolver | 2.325° | **1.484°** | **2.228°** |
| 46.0 | GeoTransolver | 15.068° | 10.097° | 15.277° |
| 57.6 | MezSolver | 3.049° | **1.738°** | **2.579°** |
| 57.6 | GeoTransolver | 18.597° | 12.244° | 18.799° |

The RMS of the predicted angle changes measures bending intensity. Mean absolute error and RMSE compare matching edges against FE. RMSE gives greater weight to large local deviations.

[View signed angle errors on the beam](figures/beam-error.png)

#### Hood deformation maps

![Full hood outer panel at 46.0 and 57.6 km/h, showing displacement magnitude at 150 ms](figures/hood-displacement.png)

The rows show FE, MezSolver and GeoTransolver on a shared linear scale of **0–400 mm**. At 46.0 km/h, hood displacement magnitude RMSE was **4.077 mm** for MezSolver and 9.869 mm for GeoTransolver. At 57.6 km/h, the corresponding values were **5.949 mm** and 13.226 mm.

[View signed hood position errors along X, Y and Z](figures/hood-error.png)

The hood maps show signed position differences along X, Y and Z on a linear ±50 mm scale. At 57.6 km/h, mean X error was +1.92 mm for MezSolver and −9.08 mm for GeoTransolver.

#### Dihedral angle errors at 150 ms

For the local angle metrics only, we track the bend at the center of the hood’s leading edge. The region includes 1,216 nodes with initial coordinates X ≥ −380 mm and −300 mm ≤ Y ≤ 300 mm. We score 2,200 shared edges with all four defining nodes inside the region.

| Speed (km/h) | Region | FE RMS<br>angle change | MezSolver<br>RMSE | GeoTransolver<br>RMSE |
| --- | --- | ---: | ---: | ---: |
| 46.0 | Front bumper beam | 3.012° | **2.228°** | 15.277° |
| 57.6 | Front bumper beam | 3.701° | **2.579°** | 18.799° |
| 46.0 | Central hood bend | 8.358° | **5.924°** | 18.218° |
| 57.6 | Central hood bend | 13.275° | **8.902°** | 24.066° |

At both speeds, MezSolver had lower final-frame dihedral angle errors than GeoTransolver on the beam and at the central hood bend. At 57.6 km/h, the hood bend RMSE still reached 8.902°, compared with 2.579° on the beam.


### Hood response errors at both speeds

For the first three metrics, we compute the mean displacement magnitude, mean Z displacement, and maximum Z displacement across the outer panel nodes at each time step. We then calculate RMSE between the predicted and FE curves at 30 matched time steps. The last two columns give centerline and overall pitch errors over the full time history for each case.

| Speed<br>(km/h) | Model | Mean displacement<br>magnitude<br>(mm) | Mean vertical<br>displacement<br>(mm) | Maximum<br>rise (mm) | XZ centerline<br>(mm) | Pitch change<br>(°) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 46.0 | MezSolver | **1.491** | 1.301 | **8.107** | **3.608** | **0.236** |
| 46.0 | GeoTransolver | 4.509 | **1.174** | 15.061 | 12.342 | 0.617 |
| 46.0 | HMGN | 44.992 | 106.046 | 186.510 | 126.751 | 1.392 |
| 46.0 | GNN + Temporal | 47.898 | 93.080 | 181.350 | 113.311 | 8.594 |
| 57.6 | MezSolver | **1.720** | **1.963** | **4.230** | **4.300** | **0.423** |
| 57.6 | GeoTransolver | 5.655 | 2.037 | 6.350 | 12.278 | 0.731 |
| 57.6 | HMGN | 35.095 | 119.335 | 205.800 | 135.607 | 3.740 |
| 57.6 | GNN + Temporal | 55.778 | 100.235 | 208.244 | 126.033 | 9.066 |

At 57.6 km/h, the FE hood reached its maximum rise at 55 ms, peaking at 259.772 mm. MezSolver and GeoTransolver both predicted the correct peak time, with peak errors of −3.638 mm and −8.933 mm, respectively. At 46.0 km/h, GeoTransolver predicted the mean vertical displacement curve more accurately, with an RMSE of 1.174 mm.

### Profiles and time histories at both speeds

The centerline plots track the same material nodes. Gray shows the initial profile, the dark dashed line shows the final FE profile, and colored lines show the models’ final profiles. The time histories show the outer panel’s mean displacement magnitude, mean vertical displacement, overall pitch change, and maximum rise. Each curve uses 30 prediction times without temporal smoothing.

#### 46.0 km/h

![46.0 km/h · 150 ms · Initial and final centerline profiles of the hood outer panel](figures/46.0-kmh-profile.png)

![46.0 km/h · 5–150 ms · Hood outer panel time histories](figures/46.0-kmh-history.png)

At 46.0 km/h, MezSolver’s centerline RMSE was 3.608 mm over the full time history and 7.643 mm at the final frame. GeoTransolver’s values were 12.342 mm and 11.449 mm, respectively. GeoTransolver’s final pitch change of −10.671° was closer to the FE value of −10.137°.

#### 57.6 km/h

![57.6 km/h · 150 ms · Initial and final centerline profiles of the hood outer panel](figures/57.6-kmh-profile.png)

![57.6 km/h · 5–150 ms · Hood outer panel time histories](figures/57.6-kmh-history.png)

At 57.6 km/h and 150 ms, the maximum rise of the hood outer panel was 243.05 mm for FE, 238.14 mm for MezSolver, and 235.43 mm for GeoTransolver. Final-frame centerline RMSE was 4.298 mm for MezSolver and 9.167 mm for GeoTransolver.

## 4. Component errors and deformed profiles

The ten components span the front compartment, passenger compartment, and interior trim. Values are 3D position RMSE in mm across all cases and time steps. For each PID, we count each surface node once and retain only nodes valid at that frame. Components can share nodes, so their results cannot be added to obtain full-vehicle metrics.

| Component | PID | MezSolver | GeoTransolver | HMGN | GNN + Temporal |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hood outer panel | 2000190 | **9.484** | 14.967 | 140.259 | 146.158 |
| Hood inner panel | 2000100 | **9.875** | 16.643 | 130.909 | 151.788 |
| Front fascia | 2000003 | **9.541** | 18.694 | 58.088 | 182.549 |
| Front bumper beam | 2000132 | **4.161** | 14.113 | 37.570 | 188.155 |
| Windshield | 2000023 | **3.748** | 6.286 | 32.712 | 91.984 |
| Roof panel | 2000103 | **3.114** | 4.829 | 24.684 | 92.577 |
| Steering mechanism body | 2000516 | **5.810** | 10.540 | 39.070 | 74.055 |
| Left front headrest foam | 2000947 | **5.907** | 14.009 | 71.265 | 167.190 |
| Left front seatback foam | 2000869 | **3.736** | 8.612 | 42.732 | 113.711 |
| Left front seat cushion foam | 2000870 | **3.048** | 6.699 | 33.385 | 83.646 |

Across all frames of the 12 cases, MezSolver had the lowest position RMSE on all ten components. The hood outer and inner panels remained harder to predict than the roof and windshield. The [component results](parts.csv) also report final-frame errors, displacement magnitude, relative vector L2 error, and the number of valid node-frame pairs scored.

[Full-history and final-frame errors for four models on ten components](focus-parts.csv)

### Component profiles by impact speed

Each row follows the same material section at **150 ms**. The three columns show **40.2, 46.0 and 57.6 km/h**. The dark dashed line represents FE, green represents MezSolver and blue represents GeoTransolver. The curves show the final positions of the material points in vehicle coordinates (mm). Each row uses fixed axis limits across speeds and equal scaling along both axes.

![Final profiles for ten components at 40.2, 46.0 and 57.6 km/h, comparing FE, MezSolver and GeoTransolver at 150 ms](figures/material-sections.png)

#### All 12 test speeds by component

Open a component to compare its full set of profiles at high resolution.

**Body and front structure**　[Hood outer panel](figures/profiles/hood-outer.png) · [Hood inner panel](figures/profiles/hood-inner.png) · [Front fascia](figures/profiles/front-fascia.png) · [Front bumper beam](figures/profiles/bumper-beam.png) · [Windshield](figures/profiles/windshield.png) · [Roof panel](figures/profiles/roof.png)

**Cabin and steering**　[Steering mechanism](figures/profiles/steering.png) · [Left front headrest](figures/profiles/headrest.png) · [Left front seatback](figures/profiles/seatback.png) · [Left front seat cushion](figures/profiles/seat-cushion.png)

#### How the profiles change with speed

Of these three speeds, the hood outer panel profile reached its lowest point at 46.0 km/h. The shapes near the center of the front fascia also differ at that speed. The table lists **final coordinates** of the sampled sections in mm, in the order **FE / MezSolver / GeoTransolver**.

| Speed (km/h) | Minimum Z on the outer hood | Maximum X on the front fascia |
| ---: | ---: | ---: |
| 40.2 | 843.2 / 845.8 / 849.2 | 33.9 / 34.9 / −14.4 |
| 46.0 | 806.9 / 809.8 / 810.6 | 44.3 / 29.2 / −20.1 |
| 57.6 | 846.2 / 847.1 / 842.4 | −5.9 / 4.5 / −22.4 |

**Sampling.** We took the longest continuous intersection between each part and the midplane of its initial bounding box. We sampled 121 points at equal intervals of initial arc length and held their interpolation weights fixed. The front fascia, bumper beam and steering mechanism use the Z midplane, with Y horizontal and X vertical. The other parts use the Y midplane, with X horizontal and Z vertical. All three curves follow the same material points. The hood centerline in Section 3 separately tracks 58 original nodes.

#### Results across all 120 sections

Position RMSE compares corresponding points in the projection plane. Shape RMSE subtracts each profile’s centroid before comparison, retaining rotation and bending. The plotted profiles retain translation.

| All 120 sections,<br>unfiltered | Position RMSE<br>(mm) | Position<br>wins | Centered shape<br>RMSE (mm) | Shape<br>wins |
| --- | ---: | ---: | ---: | ---: |
| MezSolver | **8.224** | **98** | **5.770** | **117** |
| GeoTransolver | 14.183 | 22 | 9.931 | 3 |

Pooled RMSE weights all section points equally, so cases with larger errors have more influence. Each combination counts once when tallying wins. MezSolver had lower position error in 98 combinations and lower shape error in 117. [All section results](section-candidates.csv) · [Summary by component across cases](section-summary.csv)

### How the beam and hood bend evolve over time

For each case, the table pools all valid shared edges in each region over all 30 frames. The FE column gives the RMS angle change. The other two columns give errors relative to FE.

| Speed (km/h) | Region | FE RMS<br>angle change | MezSolver<br>RMSE | GeoTransolver<br>RMSE |
| --- | --- | ---: | ---: | ---: |
| 46.0 | Front bumper beam | 3.299° | **2.250°** | 17.233° |
| 57.6 | Front bumper beam | 3.908° | **2.491°** | 19.542° |
| 46.0 | Central hood bend | 7.948° | **5.382°** | 15.612° |
| 57.6 | Central hood bend | 12.729° | **8.076°** | 21.457° |

![Dihedral angle errors on the front bumper beam and hood bend by frame and across all twelve cases](figures/bend-history.png)

The top row shows the front bumper beam and the bottom row shows the central hood bend. The left and middle columns plot time histories at 46.0 km/h and 57.6 km/h. The right column shows full-history results by speed for all 12 cases, with 46.0 km/h and 57.6 km/h highlighted in light orange.

Across all 12 cases, beam dihedral angle RMSE was 2.491° for MezSolver and 18.073° for GeoTransolver. At the central hood bend, the corresponding values were 6.813° and 17.866°. All models track the same material locations. The region stays fixed as predicted peaks move.

[Results by case and time window](bend-comparison.csv) · [Framewise dihedral angles and percentage of edges above 30°](selected-angle-time.csv)

## 5. Scoring methods and scope

### 3D fields and relative errors

Let `x₀` denote the initial coordinates, `u` the FE displacement and `û` the predicted displacement. At each node, the displacement magnitude is `||u||₂` and the position is `x₀ + u`. The sums below include only valid nodes. `N` is the total number of valid node-frames in the time window.

- Displacement magnitude RMSE is `sqrt(Σ (||û||₂ − ||u||₂)² / N)`.
- 3D position RMSE is `sqrt(Σ ||(x₀ + û) − (x₀ + u)||₂² / N)`. We sum the squares of the three components and count each node once.
- For mean relative L2, compute `100 × sqrt(sum of squared errors / sum of squared reference values)` for each frame, then average all 360 frames with equal weight. For displacement magnitude, use the difference in magnitudes and the FE displacement magnitude as the reference. For position, use the 3D position difference and the absolute FE position. For vector displacement, use the same difference as for position and the FE displacement as the reference. Summing over nodes before division avoids dividing by zero at stationary nodes.
- Mean point distance is the arithmetic mean of the 3D distances. P95 is the average of the framewise 95th percentiles of point distance. Exceedance rates use all valid node-frames.
- Let `e = û − u`. The second-difference error is the 3D RMSE of `e(t+5 ms) − 2e(t) + e(t−5 ms)`. It uses the 28 central time steps from 10–145 ms and only nodes valid in all three consecutive frames. The result is in mm, with no division by the squared time step.

### Hood geometry

- **Overall pitch** uses two fixed groups of nodes in the highest and lowest 10% of initial X coordinates. The chord runs from the low-X centroid to the high-X centroid. Compute its orientation in the XZ plane with `atan2(ΔZ, ΔX)`, subtract the initial angle and wrap the difference to [−180°, 180°). This measures panel orientation. It cannot isolate hinge rotation.
- **Overall shape and cross-section** use different treatments of rigid motion. For shape, subtract the centroid offset from each 3D position error on the hood outer panel, retaining rotation. For the cross-section, sort the 58 nodes with initial `|Y| < 6 mm` by initial X. Compare corresponding points in the XZ plane, retaining both translation and rotation.
- **Local angles.** Use physical edges shared by adjacent elements of one part, excluding triangulation diagonals. Compute the signed dihedral angle in a fixed orientation. Subtract the FE angle change from the predicted change and wrap to [−180°, 180°). FE validity and face area leave 5,408 beam edges and 2,200 hood edges. Beam error maps preserve the signed difference at each edge midpoint, average incident differences at vertices and interpolate within faces. Statistics use edge values.
- **Edge length and displacement difference between adjacent nodes** compare deformed edge lengths and relative displacement vectors between the endpoints of each shared edge, respectively. These metrics assess geometric continuity. Material strain and stress require separate evaluation.

### Fairness and limitations

1. We aligned 1,488,757 nodes by ID and initial coordinates. For each case, we excluded frame 0, applied the original `valid_displacement_training` mask at each frame and removed 86 stationary barrier nodes. Earlier HMGN and R05 results included the barrier. We rescored their raw fields and checked the FE reference values, validity masks, scored node counts and times across models.
2. MezSolver uses raw predictions from the released model, with parallel scans for temporal inference and no viewer smoothing. We reused verified full-field predictions for MezSolver, HMGN and R05 and reran GeoTransolver. Inputs were limited to known initial conditions, geometry, speed, time and each model’s own past predictions. No model received future ground-truth responses. The results apply to these specific configurations, which differ in training budget, inference precision and checkpoint selection criteria.
3. Each test speed is less than 0.2 km/h from the nearest training speed. The results mainly measure generalization to nearby speeds on a fixed mesh. We had already reviewed other models’ results on these cases during development, so this is a reused holdout set. Assessing extrapolation to other vehicles, meshes or wider speed ranges requires additional data.

## 6. Data files

| File | Rows | Contents |
| --- | ---: | --- |
| [overall.csv](overall.csv) | 4 | Whole-vehicle metrics, component errors along all three axes, exceedance rates, temporal second differences, and the node and time of peak error |
| [cases.csv](cases.csv) | 48 | Whole-vehicle and hood metrics at each speed |
| [time.csv](time.csv) | 120 | Whole-vehicle and hood statistics at each time step across 12 cases |
| [parts.csv](parts.csv) | 80 | Full-sequence and 150 ms results for 10 parts |
| [hood.csv](hood.csv) | 8 | Hood outer panel position, centroid, shape, centerline, dihedral angles and edge lengths |
| [focus-errors.csv](focus-errors.csv) | 16 | Full-sequence and final-frame component errors, bias, percentiles, exceedance rates and hood response errors for two cases and four models |
| [focus-time.csv](focus-time.csv) | 240 | Per-frame position and component errors, exceedance rates and deviations in hood response curves for two cases |
| [focus-parts.csv](focus-parts.csv) | 160 | Full-sequence and final-frame errors for ten parts in two cases |
| [frames.csv](frames.csv) | 1,440 | Sums of squared errors and squared reference values, valid node counts and hood response by model, case and time step |
| [half-section.csv](half-section.csv) | 30 | Valid node counts and 3D position RMSE by frame for the driver’s half at 46.0 km/h |
| [section-candidates.csv](section-candidates.csv) | 120 | Final section metrics across all speeds. The legacy `eligible` and `figure_rank` fields do not control the new plots. |
| [section-summary.csv](section-summary.csv) | 10 | Pooled cross-section errors and counts of lowest errors across cases for each part |
| [local-angles.csv](local-angles.csv) | 1,968 | 1,848 mesh-region results and 120 whole-part results, including the strong-fold subset |
| [selected-angle-time.csv](selected-angle-time.csv) | 720 | Per-frame dihedral angles, errors and exceedance rates for the front bumper beam and hood bend across 12 cases |
| [bend-comparison.csv](bend-comparison.csv) | 48 | Full-sequence and 150 ms statistics for the front bumper beam and central hood bend |

Use `frames.csv` to reproduce the main table in Section 1. Group rows by model and sum `mag_sse_mm2` and `u_sse_mm2` separately. Divide each sum by the sum of `valid_nodes` and take the square root to obtain displacement magnitude RMSE and 3D position RMSE, respectively. For each of the three mean relative L2 metrics, divide the corresponding sum of squared errors in each row by `u_energy_mm2` or `pos_energy_mm2` and take the square root. Average the results and multiply by 100. The table already expresses relative errors as percentages.
