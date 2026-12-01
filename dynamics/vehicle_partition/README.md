# Vehicle spatial partition

![Vehicle partition and regularized surface regions](partition.png)

The prepared partition contains **5,663 training regions** on **1,488,757 nodes**. The vehicle has 1,488,671 nodes in 5,617 physical regions. The other 86 nodes form 46 wall-only regions. All indices below refer to the packaged solver-node order.

| Geometry | Zero-based training region IDs |
| --- | --- |
| Body excluding the four wheel groups | 0–5592 |
| Front left, front right | 5593–5598, 5599–5604 |
| Rear left, rear right | 5605–5610, 5611–5616 |
| Auxiliary walls | 5617–5662 |

### How the partition was designed

Design case F110 belongs to the training split. Its time-sampled edge deformation (RMS logarithmic stretch) determines the density of regions within connected components. Larger deformation assigns greater partitioning weight and more spatial resolution. Cuts respect reference connectivity, followed by constrained boundary smoothing. The outer roof and hood use local chart rectangles; the front bumper cover uses chart triangles. The four wheels keep six concentric radial bands each. The [design settings](partition_method.json) record the physical times, weighting rule, smoothing settings and changes by part. The mesh stores the final training ownership directly, so running the partition optimizer again is unnecessary to reproduce the training graph.

### Use the exact partition

From the repository root:

```bash
git lfs install --local
git lfs pull --include="dynamics/vehicle_partition/assets/**"
python dynamics/vehicle_partition/verify_partition.py
```

| File in `assets/` | Contents |
| --- | --- |
| `mesh_5663.npz` | Reference coordinates in mm, solver IDs, triangles, node ownership, core nodes, physical adjacency, 7,288 directed region links and training features |
| `region_sdf_5663.pt` | Node and region geometric descriptors for the same mesh |
| `solver_region_labels.npz` | Node, shell, solid and beam labels for FE post-processing; the wall sentinel here is −1 |
| `wheel_training_groups.npz`, `seam_pairs.npz` | Wheel, rim, interface and 25,048 shell-supported cross-region seam edges |
| `barrier_contacts.npz` | Oriented node pairs for the fixed front wall, with a deterministic [generator](BARRIER_CONTACTS.md) |
| `material_weights.json`, `training_region_ids.npy` | Material priorities and compact training IDs |
| `validation_node_rows.npy`, `validation_patches.json` | Fixed Stage 1 evaluation rows and the validation patch panel |
| `joint_validation_patches.json` | Validation panel expanded to cover all front-barrier candidate regions in joint refinement |

```python
import numpy as np

with np.load("dynamics/vehicle_partition/assets/mesh_5663.npz") as mesh:
    solver_ids = mesh["node_ids"]
    region = mesh["node_patch"]       # same row index as solver_ids and xyz
    front_left_rows = np.flatnonzero((region >= 5593) & (region <= 5598))
    roof_patch_417 = mesh["xyz"][region == 417]
```

The [manifest](manifest.json) defines all 116 cases, 92/12/12 train/validation/test splits, the original time grids in seconds and training normalization. The packaged geometry can be inspected without case responses. For training, mount the matching prepared response directory at `training_hdf5/` next to the manifest. It must contain `cases/<case>.h5`, `Toyota_yaris_116_front_v4.h5`, `dataset_manifest.json`, `training_masks.h5` and `element_activity.h5`. For example, run the following from this directory:

```bash
ln -s /path/to/prepared/vehicle_responses training_hdf5
```

Use the checksums in [checksums.json](checksums.json) for asset transfer. The mesh SHA-256 is `b886dd2bae7d12fbfdebd09348c590127c0d85c0e1486fbb5df39f765ed4ccdb`. All three stages use this ownership and node order.
