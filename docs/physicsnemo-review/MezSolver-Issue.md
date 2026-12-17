# 🚀[FEA]: Multiscale Evolution of Regional Latents in Z-Space for Stable Long-Horizon Physical Prediction

| Feature request field | Selection |
| --- | --- |
| Request type | New Feature |
| Priority | Medium |

## Problem to solve

We propose adding **MezSolver** to PhysicsNeMo to predict transient displacement fields on large finite element meshes. In the Toyota Yaris frontal impact example, the inputs are the reference mesh, the initial displacement field, and the impact speed. The goal is to predict three displacement components at nearly 1.5 million nodes over 150 ms.

Two challenges motivate this design.

- **Preserving connectivity across region boundaries.** A fold in the hood can cross a partition boundary. Predicting the deformation along that fold requires information from both sides. Adjacent regions need access to some of the same nodes. Each node should contribute to pooling only in its own region and receive a single displacement prediction.
- **Preserving information about motion.** A node can pass through the same position during loading and rebound while moving in opposite directions. An encoder trained only to reconstruct the current displacement field has little incentive to retain information that helps predict how the field will evolve.

### Proposed approach

MezSolver represents each mesh region with a latent state vector. It predicts trajectories in the space of these regional states (**Z-space**) and decodes displacements at the requested nodes.

1. **Encode the mesh using its topology.** Mesh connectivity, part assignments, and local geometry guide the partition. Each node belongs to the core of one region and may serve as a halo node in others. Core and halo nodes both participate in message passing. Multiscale attention pooling aggregates only core nodes, and adjacent regions exchange information through a region graph.
2. **Train the encoder to capture dynamics.** An auxiliary one-step predictor estimates the next state from two consecutive latent states and the corresponding time increments. The loss measures errors in both the predicted latent state and the decoded displacement field.
3. **Predict the trajectory from the initial state.** A Mamba-based temporal model combines the initial regional states, the prescribed loading conditions, and the query times. In the vehicle example, impact speed specifies the loading condition. At inference time, the only observed displacement field is the one at time zero.
4. **Decode at selected nodes.** A coordinate-conditioned decoder combines local coordinates, static mesh features, and regional states. Users can recover the full displacement field in solver node order or request the nodes of a particular component.

## Alternatives considered

- **Message passing on the full mesh** preserves connectivity, but storing intermediate node and edge features at every time step can be expensive on a full vehicle mesh.
- **Global latent vectors and learned soft assignments** can compress nodal features. Explicit regions also provide a direct mapping to physical parts and a connectivity graph that constrains how regions interact.
- PhysicsNeMo's [`partition_cells()`](https://github.com/NVIDIA/physicsnemo/blob/f894513090064ca1181f074c5e7a4ce454de4a14/physicsnemo/mesh/remeshing/_partition.py) assigns each cell to the seed nearest its centroid. Our use case also requires unique node ownership, halo neighborhoods, part constraints, and a mapping back to the solver's node order.
- The [existing crash example](https://github.com/NVIDIA/physicsnemo/tree/f894513090064ca1181f074c5e7a4ce454de4a14/examples/structural_mechanics/crash) supports several surrogate models. MezSolver would complement it by predicting regional trajectories and decoding nodal displacements on demand.

### Proposed contribution

We plan to submit one pull request covering the experimental model, mesh partitioning and graph construction, API documentation, optional dependencies, regression tests, and a Toyota Yaris frontal impact example with three training stages.

The core tests run independently of the vehicle example. Configuration checks and sample inference with the released checkpoints run on a CPU. Full training requires GPUs and separately supplied HDF5 simulation data.

### Questions for maintainers

1. Should the node ownership and halo construction utilities initially live in `physicsnemo.experimental.models.MezSolver.preprocessing`? Which operations would be better served by existing `physicsnemo.mesh` interfaces?
2. The vehicle example uses a fixed mesh, HDF5 trajectories, and three training entry points. Would you prefer a dedicated `examples/vehicle_crash` directory or a training workflow within the existing crash example?

[Model and preprocessing code](https://github.com/TSYG-Beijing/MezSolver-review/tree/08b4db30553e503a8c8c2db022bad7ac87ad1b9b/physicsnemo/experimental/models/MezSolver) · [Vehicle example and reproduction instructions](https://github.com/TSYG-Beijing/MezSolver-review/blob/08b4db30553e503a8c8c2db022bad7ac87ad1b9b/examples/vehicle_crash/README.md)
