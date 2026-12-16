# Whole-part vehicle partition

The partition covers 1,488,757 nodes in 5,055 training regions. It assigns each
of 288 cabin parts a single region by its part ID. Material and location
describe each part.
Shared nodes have a unique owner. Seven attached null-material seat covers use
their supporting node owners. Each of the four wheels retains six concentric
rings. The 5,009 physical regions and 46 barrier regions have separate contiguous
ranges.

Run the [CPU partition example](../../../docs/api/partition_mesh.py) to
compare automatic and manually adjusted boundaries on a small synthetic
mesh. The [MezSolver API][api] accepts either set of labels.

The vehicle uses an [engineering-adjusted partition](PARTITIONING.md#optional-engineering-adjustments).
The external archive `regularized.npz` holds the physical labels before
barrier grouping and cabin merging. You only need it to [rebuild][rebuild]
from the earlier base mesh. The published mesh is ready for training and
inference.

[rebuild]: PARTITIONING.md#rebuild-the-training-mesh
[api]: ../../../docs/api/models/MezSolver.rst#partition-a-finite-element-mesh

See [How the Toyota Yaris mesh is partitioned](PARTITIONING.md) for the
original construction, verified merge algorithm and shell renderings.

## Verify a local or external partition

Fetch the Git LFS objects in this checkout or extract the
[English inference bundle][bundle]. Run the following commands from the
repository root with Python 3.11 or newer and NumPy. For the extracted
bundle, set `DATA` to its `MezSolver_carcrash_test/vehicle_partition`
directory instead.

```bash
P=examples/vehicle_crash/preprocessing
DATA=examples/vehicle_crash/vehicle_partition
python "$P/verify_partition.py" --partition "$DATA"
python "$P/replay_partition.py" --partition "$DATA"
```

The [preprocessing commands](../preprocessing/) compare the partition metadata,
split membership and all 13 checksums in `$DATA` with the reference metadata
in `vehicle_partition/` before reading the mesh. If you omit `--partition`,
they use the reference directory next to `preprocessing/`.

## Partition files

| File in `assets/` | Use |
| --- | --- |
| `mesh_5055.npz`, `region_sdf_5055.pt` | Reference coordinates, training topology, region features and signed-distance features |
| `whole_cabin_parts.json`, `solver_region_labels.npz` | Part names, materials and region IDs, plus nodal and element labels in solver order |
| `training_region_ids.npy`, `parent_core_overlaps.npz` | Training ID list and prior-to-current region overlap by node count |
| `material_weights.json`, `wheel_training_groups.npz` | Training weights and per-wheel interior and attachment topology |
| `seam_pairs.npz`, `barrier_contacts.npz` | Physical seam edges and oriented vehicle/barrier contact pairs |
| `validation_patches.json`, `validation_node_rows.npy` | Fixed validation patch and node panels |
| `joint_validation_patches.json` | Joint validation panel with additional contact-support regions |

The manifest records the partition provenance, the train-only reference case used
for the deformation-informed partition, asset hashes, simulation file identities
and split membership. The included contact catalog has 4,690 pairs. To reproduce
the pairs from the reference mesh, choose a new output file. The generator
refuses to overwrite an existing contact catalog.

```bash
python "$P/build_barrier_contacts.py" --mesh "$DATA/assets/mesh_5055.npz" \
    --output barrier_contacts.regenerated.npz
```

These checks read only the partition. Follow the [vehicle example](../README.md)
to connect your simulation data and launch training.

[bundle]: https://github.com/TSYG-Beijing/MezSolver-review/releases/download/MezSolver_carcrash_test-v3/MezSolver_carcrash.zip
