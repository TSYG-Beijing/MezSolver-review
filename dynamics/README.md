# Partitioned mesh dynamics

This recipe forecasts U1, U2 and U3 in millimetres on a fixed crash mesh. The vehicle example includes the spatial partition, wheel and seam catalogs, and a fixed-barrier contact catalog. The [partition guide](vehicle_partition/README.md) covers the mesh, case split and response mount.

| Phase | Training | Vehicle recipe |
| --- | --- | --- |
| Spatial encoding | Train a graph autoencoder with regional tokens and a two-observation, one-step auxiliary predictor. Supervise reconstruction, one-step displacement, circular-assembly interior and interface edges. | 500 epochs, 16 requested regions per rank |
| Trajectory prediction | Freeze the spatial model. Forecast from the initial field and known conditions. Use four temporal state-space blocks, hidden width 192, state dimension 32, two spatial exchange layers, same-time neighbour exchange between blocks and a learned latent velocity baseline. | 900 epochs, 256 updates per epoch, 4 supervised future frames per draw |
| Joint refinement | Initialize from the best trajectory checkpoint. Update the encoder, decoder, temporal predictor and **Dynamics Correction Network（动力学修正网络）** together. Score the corrected forecast against node displacement, displacement differences on circular-assembly interior and interface edges, seam gradients and unilateral contact. | 200 epochs, 256 updates per epoch, contact sampling fraction 0.15, penetration weight 0.01 |

The trajectory and joint phases sample **two of four frames from 110–150 ms** and two from outside the window for the supplied time grid. Unstratified draws would average 1.2 frames in this interval. The displacement, circular-assembly edge, seam and contact objectives use the selected frames. The variance-normalized latent objective also retains its separate late-frame weight.

## Install and run

Use a dedicated checkout of the PhysicsNeMo base used by this review. From the MezSolver-review root on Linux, with a compatible PyTorch environment:

```bash
git lfs install --local
git lfs pull --include="dynamics/vehicle_partition/assets/**"
git clone https://github.com/NVIDIA/physicsnemo.git ../physicsnemo-dynamics
git -C ../physicsnemo-dynamics checkout f32f11b3c63b683af3b2af1afce49a105019974c
cp -R dynamics/physicsnemo/experimental/models/partitioned_mesh ../physicsnemo-dynamics/physicsnemo/experimental/models/
python -m pip install -e ../physicsnemo-dynamics
EX=dynamics/examples/structural_mechanics/partitioned_mesh_displacement
python -m pip install -r "$EX/requirements.txt"
python dynamics/vehicle_partition/verify_partition.py
```

The Stage 1–3 trainers use the R08 hybrid node objective: standardized MSE for
U1 and RMS-scaled Smooth L1 (beta 0.5) for U2 and U3. Circular-assembly edge
supervision compares predicted and target relative displacements.

Mount the response directory as described in the partition guide. Then run the phases in order. The statistics step fits per-coordinate latent variances on training cases with the selected spatial weights. A fresh spatial model needs its own fit.

```bash
export GPUS=8
export OUTPUT_DIR="$PWD/dynamics/runs"
bash dynamics/train_vehicle.sh spatial
bash dynamics/train_vehicle.sh statistics
bash dynamics/train_vehicle.sh trajectory
bash dynamics/train_vehicle.sh joint
```

The launcher defaults to `dynamics/vehicle_partition`. To train on another
prepared partition, set `VEHICLE_PARTITION` to the directory containing its
`manifest.json` and `assets/`. See the [R08 launch instructions](../examples/vehicle_dynamics/README.md#r08-whole-part-training)
for the 5,055-region whole-part partition.

`bash dynamics/train_vehicle.sh all` runs the same sequence. Each training phase selects its own `best.pt` on validation and saves `last.pt` for resuming the same configuration. The three entry points and all loss/precision/cache options are available from the [training example](examples/structural_mechanics/partitioned_mesh_displacement/README.md). For CPU development, use its synthetic dataset and the regression tests.

## Dynamics correction and evaluation

For the bundled 5,663-region partition, the trajectory validation panel contains 222 regions. None contains a slave node from the front-wall contact catalog. Joint refinement evaluates the union of this panel and all 27 candidate-bearing regions (249 total), so validation can report penetration at the monitored contact nodes. For cross-stage comparisons use the same panel or full mesh. The validation selection score retains the displacement and circular-assembly terms; penetration RMSE is reported separately.

The zero-initialized residual head starts with the decoded displacement. It exchanges messages along the supplied circular-assembly and seam edges. At contact candidates it uses a learned normal correction on the slave. The unilateral penalty is the mean squared negative part of the corrected signed gap, scaled by the squared contact length scale. An open gap contributes zero. Inference uses the initial observation mask, reference positions, oriented pairs and the model forecast. The fixed-wall example covers 4,690 candidate nodes. Its scope and finite-sliding limits are described in the [contact guide](vehicle_partition/BARRIER_CONTACTS.md).

```bash
python "$EX/evaluate_components.py" --manifest dynamics/vehicle_partition/manifest.json \
    --checkpoint "$OUTPUT_DIR/joint/best.pt" --split val --full-mesh \
    --output "$OUTPUT_DIR/joint/validation_components.json"
python "$EX/export_models.py" --checkpoint "$OUTPUT_DIR/joint/best.pt" --output "$OUTPUT_DIR/export"
python -m pytest -q "$EX/tests" dynamics/vehicle_partition/test_build_barrier_contacts.py
```

For inference, use `load_trajectory_bundle` in [prediction_bundle.py](examples/structural_mechanics/partitioned_mesh_displacement/displacement/prediction_bundle.py) and pass the restored correction module to `predict_trajectory`. The export includes the spatial and temporal modules, trajectory clock, correction module and its mesh-bound topology. Compare the full vehicle relative L2, per-assembly RMSE, seam jump RMSE and candidate penetration RMSE on the same cases, nodes and times when measuring the effect of joint refinement.
