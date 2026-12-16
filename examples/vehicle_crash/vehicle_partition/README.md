# Whole-part vehicle partition

The partition covers 1,488,757 nodes in 5,055 training regions. It assigns each
of 288 cabin parts a single region by its part ID. Material and location
describe each part.
Shared nodes have a unique owner. Seven attached null-material seat covers use
their supporting node owners. Each of the four wheels retains six concentric
rings. The 5,009 physical regions and 46 barrier regions have separate contiguous
ranges.

Run the [CPU partition example](../../../docs/api/partition_mesh.py) on
a small synthetic mesh. The [reconstruction guide][rebuild] shows how to
rebuild the regional graph, encoder features and solver element labels from
the external inputs. Use the [model API][api] for another mesh.

[rebuild]: PARTITIONING.md#rebuild-the-training-mesh
[api]: ../../../docs/api/models/partitioned_mesh.rst#partition-a-finite-element-mesh

See [How the Toyota Yaris mesh is partitioned](PARTITIONING.md) for the
original construction, verified merge algorithm and shell renderings.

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
the pairs from the reference mesh, run the generator with a separate destination.

```bash
python examples/vehicle_crash/vehicle_partition/build_barrier_contacts.py \
    --output barrier_contacts.regenerated.npz
```

Run the verifier from the repository root after preparing the mesh files.
It reads only the partition. Follow the [vehicle example](../README.md) to
connect your simulation data and launch training.

```bash
python examples/vehicle_crash/vehicle_partition/verify_partition.py
```
