# Vehicle crash displacement prediction

This example trains a spatial autoencoder, a temporal trajectory predictor and a joint dynamics correction network from scratch on 116 frontal impact cases. All stages predict the three nodal displacements U1, U2 and U3 in millimetres. The impact speed, undeformed geometry, initial state and target times condition the open-loop trajectory.

The [branch decoder training recipe](branch_decoder/README.md) includes the 36 vehicle part decoders and the Stage 3 fine-tuning run initialized from Stage 2 epoch 749.

The [R11_1214 recipe](branch_decoder/recipes/R11_1214/README.md) trains from random initialization on one eight-GPU node. It adds three residual branches, joint decoder training and a learned geometry correction. It also requires the matching static mesh graph.

## Prepare the example

1. [Install the model in PhysicsNeMo](../../README.md#install-the-models) and install the [training requirements](../../main/training/requirements.txt) in the same Python environment. Use a Bash shell and CUDA GPUs supporting bfloat16 for this recipe.
2. Fetch the partition and verify its region ownership, wheel rings, seams, contact panel and asset checksums. Run these commands from the repository root.

   ```bash
   git lfs pull --include="examples/vehicle_crash/vehicle_partition/assets/*"
   python examples/vehicle_crash/vehicle_partition/verify_partition.py
   ```

3. Supply the corresponding Toyota Yaris trajectories from your own dataset. Set `TOYOTA_DATA` to the absolute path of the prepared data directory and link it to the relative path used by the published manifest.

   ```bash
   ln -s "$TOYOTA_DATA" examples/vehicle_crash/vehicle_partition/training_hdf5
   ```

   The data directory must contain `dataset_manifest.json`, `Toyota_yaris_116_front_v4.h5`, `training_masks.h5`, `element_activity.h5` and `cases/<case_id>.h5` for all 116 cases. The [manifest](vehicle_partition/manifest.json) fixes the order of nodes, the frame clocks, displacement normalization and the disjoint splits of 92 training, 12 validation and 12 test cases. See the [data format](../../main/training/DATA_FORMAT.md) and [partition design](vehicle_partition/README.md).

### Install and check Mamba for temporal training

In the Linux training environment with CUDA-enabled PyTorch, use the matching
CUDA toolkit to install the fused `mamba_ssm` selective-scan extension. The
check runs a small BF16 forward and backward pass at the vehicle model's width
and state dimension on one visible GPU. It requires no vehicle data.

```bash
python -m pip install --no-build-isolation -r main/training/requirements-mamba.txt
python main/training/displacement/scan_backend.py --width 192 --state-dim 32 --frames 31
```

## Train

Run from the repository root with a fresh output directory. `GPUS` is the number of GPUs **per node**. The default is one node with eight GPUs. A change in the total rank count changes the effective batch size.

```bash
GPUS=8 OUTPUT_DIR="$PWD/runs/vehicle_crash" bash examples/vehicle_crash/train_vehicle.sh
```

For **one node with 16 GPUs**, run the distributed check and then start training in the same shell.

```bash
export NNODES=1 GPUS=16 OUTPUT_DIR="$PWD/runs/vehicle_1x16"
bash examples/vehicle_crash/train_vehicle.sh check
bash examples/vehicle_crash/train_vehicle.sh all
```

For **two nodes with eight GPUs each**, use the same repository revision, CUDA environment and absolute paths to the partition, trajectories and output on both nodes. The output directory must be shared so every rank can read the selected checkpoints and latent statistics. Run the block below on **both nodes**, setting `NODE_RANK=0` on the first and `NODE_RANK=1` on the second. Set `MASTER_ADDR` to the first node's address on the network joining the two machines. For the full Mamba recipe, reserve 13 consecutive TCP rendezvous ports starting at `MASTER_PORT` (29500–29512 in this example). The standalone `check` uses the first two. Both nodes also need peer connectivity for Gloo and NCCL.

```bash
export NNODES=2 GPUS=8 NODE_RANK=0  # use NODE_RANK=1 on the second node
export MASTER_ADDR=node0.example.org MASTER_PORT=29500
export OUTPUT_DIR=/shared/runs/vehicle_2x8
bash examples/vehicle_crash/train_vehicle.sh check
bash examples/vehicle_crash/train_vehicle.sh all
```

The input handoff receipt records the global rank count in `requested_workers`, the per-node request in `requested_local_workers`, and the number of CUDA devices visible to the verifier in `visible_gpus`. Completed stages are checked against the global rank count. For both 16-rank layouts, start a fresh run. Resuming an existing eight-rank checkpoint within the same stage requires eight ranks and its original rank-local RNG states.

| Phase | Training | Artifact passed to the next phase |
| --- | --- | --- |
| Spatial autoencoder | 500 epochs; same-frame reconstruction plus one-step supervision | `spatial/best.pt`, selected on validation |
| Latent statistics | Encode 24 training cases using the selected spatial encoder | `latent_statistics.pt`, tied to the SHA-256 of `spatial/best.pt` |
| Temporal predictor | 900 epochs; frozen spatial model, open-loop temporal prediction | `trajectory/best.pt`, selected on validation |
| Joint training | 200 epochs; unfreeze the autoencoder and temporal model and train the mesh correction network | `joint/best.pt` |

Each training epoch runs 256 optimizer updates. The temporal stages sample four distinct positive-time frames per update, reserving half their frame budget for 110–150 ms when available. The model uses four temporal layers, state size 32, two region-exchange layers and the fused `mamba_ssm` scan. The launcher checks the CUDA kernel before
starting Stage 2. For a new run using the earlier PyTorch scan, set
`SCAN_BACKEND=parallel` on the launch command. Stage 3 and evaluation use the
backend saved in the Stage 2 model. A resumed Stage 2 run requires its original
source revision, rank count, configuration and backend. The launcher verifies the selected parent checkpoints and training-only latent statistics and writes receipts under `$OUTPUT_DIR/verification`. To run the phases separately in the same output directory, pass `spatial`, `statistics`, `trajectory` and `joint` in that order.

The displacement objective uses standard-deviation-normalized MSE for U1 and RMS-normalized Smooth L1 (beta 0.5) for U2 and U3. It retains inverse-region-size weighting and material weights (both powers 1), wheel interior and interface weights of 0.2 and 0.1, a temporal seam gradient weight of 0.005 and a joint penetration weight of 0.01. Checkpoint selection includes the wheel validation panel with weight 0.1.

Stage 1 uses a deformation gradient tensor weight of 0.0001. Stages 2 and 3 use 0.01. All three stages use a nodal displacement rate weight of 0.01 and an edge displacement gradient weight of 0.005. The tensor compares predicted and simulated `F = I + grad_X u` using a local least-squares fit in reference coordinates on the geometrically observable directions. The displacement-rate term uses physical frame intervals and a velocity scale of 10,000 mm/s. The edge gradient measures displacement change per reference edge length. These terms supplement the wheel, seam and contact supervision.

## Evaluate

The following command evaluates the joint validation-best checkpoint on the complete test split. It scores the full mesh for each positive-time frame. Replace `test` with `val` to evaluate the validation split and use a distinct output filename.

```bash
python main/training/evaluate_components.py \
  --manifest examples/vehicle_crash/vehicle_partition/manifest.json \
  --checkpoint runs/vehicle_crash/joint/best.pt --device cuda \
  --split test --full-mesh --patches-per-batch 8 \
  --output runs/vehicle_crash/test_components.json
```

The output includes per-case and pooled component RMSE (mm) and relative L2 on valid displacement targets. Each temporal forecast uses the initial condition and prescribed times; simulated future responses are used for scoring.
