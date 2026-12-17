# 🚀[FEA]: Multiscale Evolution of Regional Latents in Z-Space for Stable Long-Horizon Physical Prediction

| Feature request field | Selection |
| --- | --- |
| Request type | New Feature |
| Priority | Medium |

## Problem to solve

We propose **MezSolver**, an experimental PhysicsNeMo model for predicting transient displacement fields on large finite element meshes. In our frontal impact example, the model receives the reference mesh, the initial displacement field and the impact speed. It predicts three displacement components at 1,488,757 nodes for 30 time points up to 150 ms.

Two aspects of this problem affect how we represent the mesh and train the encoder.

- **Deformation spans regional boundaries.** A fold in the hood can extend across several regions. The encoder needs information from both sides of each boundary. Pooling and reconstruction must still count each physical node once.
- **Reconstruction alone can miss motion.** A node can pass through the same position during loading and rebound. Training on a sequence of states can encourage the encoder to preserve features that help distinguish the two phases.

### Proposed approach

MezSolver represents each region by a multiscale latent vector. We call the space of these regional states **Z-space**.

1. Give each node a unique core region and include it in neighboring halos as needed for message passing. Pool core nodes at multiple spatial scales and exchange features along the region graph.
2. During spatial training, use an auxiliary predictor to estimate a third latent state from two consecutive states and their time increments. Supervise both the latent prediction and its decoded displacement field.
3. At inference, condition a selective state-space model on the initial regional states, mesh features, loading condition and query times. Only the initial displacement field is observed.
4. Decode the requested nodes using local coordinates and mesh attributes. Recover the full vehicle in solver node order or query the nodes of a component.

### Proposed scope and evidence

We propose one pull request covering the experimental model, finite element preprocessing, a three-stage vehicle training example, inference, tests and API documentation. The portable path uses PyTorch. The [v4 release](https://github.com/TSYG-Beijing/MezSolver-review/releases/tag/MezSolver_carcrash_test-v4) provides a mesh, a graph, trained weights and one initial state for a CPU or CUDA forecast. The proposed launcher supports deterministic inference on a fixed CUDA environment. The verifier offers exact checks against pinned outputs and numerical comparisons between forecasts with the same node order, time grid and model identity. Full training requires Linux, CUDA, the fused selective scan and access to the original simulation histories.

On a fixed vehicle mesh, the selected ensemble achieved a position RMSE of **4.2101 mm** on 12 validation trajectories and **3.9380 mm** on 12 separate test trajectories. An earlier deterministic replay on Linux with the fused CUDA scan reproduced the archived displacement fields for all 720 frames across both splits. The [evaluation report](https://github.com/TSYG-Beijing/MezSolver-review/blob/58e86bba7cb362e31d5f0f6393c90a89181bb157/docs/benchmarks/yaris-1214/reproduction-v4.md) describes the speed split and error definitions. These results characterize interpolation over impact speed for this mesh and time horizon. We consulted the test set during development. Generalization to new geometries and longer horizons remains open.

## Alternatives considered

- Full-mesh message passing preserves local connectivity. Retaining node and edge features over many time steps can make memory usage prohibitive for large meshes.
- A single global latent state reduces the size of the temporal problem. Explicit regions retain a direct mapping to parts and supply a sparse graph for local exchanges.
- PhysicsNeMo's [cell partitioner](https://github.com/NVIDIA/physicsnemo/blob/f894513090064ca1181f074c5e7a4ce454de4a14/physicsnemo/mesh/remeshing/_partition.py) assigns cells to seeds. The vehicle workflow also needs node ownership, halos, part constraints and a mapping back to solver order.

### Questions for maintainers

1. Which ownership, halo or topology operations should use the existing `physicsnemo.mesh` interfaces? We propose keeping model-specific logic in `physicsnemo.experimental.models.MezSolver.preprocessing`.
2. Would you prefer a dedicated `examples/vehicle_crash` workflow or an extension of the [existing crash example](https://github.com/NVIDIA/physicsnemo/tree/f894513090064ca1181f074c5e7a4ce454de4a14/examples/structural_mechanics/crash)?

### Implementation and verification

[Contribution branch](https://github.com/TSYG-Beijing/physicsnemo/tree/feature/mezsolver) · [Code changes from `f89451309006` to `fd67d5b818e7`](https://github.com/TSYG-Beijing/physicsnemo/compare/f894513090064ca1181f074c5e7a4ce454de4a14...fd67d5b818e70e10f8b7d730bacfdb6f9a0cdd41) · [CPU and H100 verification](https://github.com/TSYG-Beijing/MezSolver-review/blob/58e86bba7cb362e31d5f0f6393c90a89181bb157/docs/benchmarks/yaris-1214/reproduction-v4.md#deterministic-cuda-inference)

[Model source](https://github.com/TSYG-Beijing/MezSolver-review/tree/58e86bba7cb362e31d5f0f6393c90a89181bb157/physicsnemo/experimental/models/MezSolver) · [Vehicle example](https://github.com/TSYG-Beijing/MezSolver-review/blob/58e86bba7cb362e31d5f0f6393c90a89181bb157/examples/vehicle_crash/README.md)
