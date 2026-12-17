# How the Toyota Yaris mesh is partitioned

The training mesh assigns **1,488,757 nodes to 5,055 regions**. A region's
*core* is the set of nodes it owns. Each node has exactly one core, even where
several parts share a joint. A graph batch can also read neighboring nodes to
compute features without assigning them a second owner.

The partition keeps 288 selected cabin parts intact and preserves six radial
bands on each wheel. It uses the same reference geometry and solver node order
for all 92 training, 12 validation and 12 test trajectories.

![Vehicle shell regions on the undeformed mesh](figures/partition-overview.png)

The view hides the barrier. Colors repeat across regions. Each triangle takes
the region of its source shell element. Node counts throughout this document
include nodes belonging to solids and beams as well.

## Optional engineering adjustments

For a new mesh, pass the labels from `adaptive_partition` directly to
`partition_mesh` or edit the boundaries first. For example, an engineer
can move a boundary to follow a flange while preserving a wheel band.
The [API guide][adjust] explains how to check the solver node order,
import edited labels and update element assignments.

The vehicle example uses **engineering-adjusted labels**. The archived
`regularized.npz` stores the result of that step. It records the final
choice of physical boundaries before the cabin merge, without an edit
history identifying which changes were manual or tool-assisted.

| Stage | Result for this vehicle |
| --- | --- |
| Automatic partition | The historical response-weighted cut produced 5,617 physical regions, including 24 wheel bands. |
| Engineering adjustments | The region count stayed at 5,617. In solver order, 32,427 of 1,488,757 node labels (2.18%) differ from the historical candidate. Wheel bands and the barrier mask are unchanged. |
| Barrier grouping | Assigning the 86 barrier nodes to 46 groups produced a parent mesh with 5,663 regions. |
| Whole-part merge | Replacing 896 cabin regions with 288 whole parts left 5,009 physical regions and 46 barrier groups, for 5,055 training regions. |

Keep the two integer vectors in the same solver order. `node_ids[i]`
identifies the solver node. `node_region[i]` gives its physical region
(0–5616 in this archive) or −1 for a barrier node. The training mesh
assigns separate nonnegative core IDs to the barrier nodes.

**Using the published mesh** requires no manual editing or external
partition inputs. For **exact reconstruction**, start from the verified
parent, or supply the original base mesh and the archived adjusted labels.
The vehicle CLI checks the input hashes. Use the [generic API][api] for
your own partition files.

## Rebuild the training mesh

Follow the [installation guide](../../../README.md#install-the-models).
The [preprocessing commands](../preprocessing/)
call the [partition API][api] in
`physicsnemo.experimental.models.MezSolver.preprocessing`. Run them from
the repository root. They read the vehicle metadata from `vehicle_partition/`
by default. First [verify the partition assets](../README.md#prepare-the-example). Historical inputs for rebuilding the mesh are
supplied separately.

### Stretch precision and replay

For new training meshes, `nodal_stretch` uses relative displacements.
For reference edge `e = Xj - Xi` and displacement difference `d = uj - ui`,
its log stretch is the following expression before clipping.

```text
0.5 * log1p(dot(d, 2 * e + d) / dot(e, e))
```

Subtractions, products and accumulation use float64. The final nodal RMS
uses float32. This cancels a uniform displacement before any coordinates
are shifted and retains small changes in edge length. It cannot recover
information lost when a solver rounded its original displacement samples.

The [replay record](../reference/partition_replay.json) separates the
early partition experiment from the production mesh.

| Check | Result |
| --- | --- |
| Uniform translation on the full vehicle | Zero response at all 1,488,757 nodes |
| Historical response and automatic labels | Zero differences against both original arrays |
| Relative versus historical candidate | 276,266 node label IDs differ. The cut status changes on 62,664 physical edges. |
| Rebuilt parent | All 33 arrays and the compressed archive match |
| Final 5,055-region mesh | All 33 arrays, 1,488,757 node assignments and 1,519,684 element labels match |
| Downstream topology | Both graph files and all 14 arrays match |

The 276,266 differences measure sensitivity to the stretch calculation
**before** engineering adjustments. The 32,427 differences above compare
the historical candidate with the adjusted labels. The final merge
derives the training assignments independently of the released mesh.

### Rebuild from the independent parent

[build_partition.py](../preprocessing/build_partition.py) derives the whole-part membership
from primary topology owners, the topology-to-PID table and **only the
ordered PIDs** in the cabin catalog. It never uses the catalog's target
IDs, old region lists, saved node counts or the published overlap map to
assign nodes. The original wheel bands remain distinct. Auxiliary groups
use their ascending original IDs. The assignment hashes are checked on
every run. Output directories must be new.

```bash
P=examples/vehicle_crash/preprocessing
python "$P/build_partition.py" --mesh /path/to/mesh_5663.npz \
    --elements /path/to/shared_mesh.h5 \
    --normals /path/to/reference_normals.h5 \
    --output ./repartitioned --strict-bytes
```

| Input | Purpose |
| --- | --- |
| `--mesh` | Parent geometry, edge CSR, independent ownership, wall mask and encoder features |
| `--elements` | Optional solver `nodes/ids` and `elements/{shell,solid,beam}` containing `node_indexes` and `part_ids` |
| `--normals` | Optional reference surface areas, solver IDs, topology owners and direction coherence threshold |
| `--compare` | Check array order, shapes, dtypes and values against the local release after reconstruction |
| `--strict-bytes` | Include the array comparison and require matching archive bytes |

Install `h5py` for the optional HDF5 inputs. Omit `--normals` to write
`partition.npz` with the five ownership and adjacency fields and the
physical node labels. The complete feature cache requires the original
surface areas. Omit `--elements` to skip solver element labels. Both
modes write the training IDs, parent overlap counts and old-to-new map.

Vote on each element's distinct corner nodes **before** collapsing
parent labels. Apply the PID override last. Voting directly on final
node labels misassigns 16 beams in this vehicle. Across primary and
auxiliary groups, regeneration matched all 1,488,757 node rows and all
1,519,684 shell, solid and beam rows.

The full reference run reproduced all 33 mesh fields and byte-identical
`mesh_5055.npz`, `solver_region_labels.npz`, `parent_core_overlaps.npz`,
`training_region_ids.npy` and `old_to_new_training_region.npy`.
The last file's digest is listed below. To use the rebuilt cache with
the [static graph builder](../preprocessing/build_topology.py), pass its explicit path.

```bash
python "$P/build_topology.py" \
    --mesh ./repartitioned/mesh_5055.npz \
    --surface /path/to/triangulated_surface.npz --output ./rebuilt_graph
```

The original shell and solid surface is required for that command.
The two resulting graph files matched the release byte for byte.
This workflow rebuilds the partition and static graph. It leaves
separate training artifacts such as the signed-distance cache and the
validation panels unchanged.

### Rebuild the parent from the archived physical labels

Use this route if you have the earlier base mesh and `regularized.npz`.
The `--regularized` option checks the archived SHA-256 in
[candidate_config.json](candidate_config.json), the solver node order and
the barrier mask. The first command reconstructs the final ownership and
solver labels directly. The second builds the full parent cache including
its geometric features for the subsequent merge.

```bash
P=examples/vehicle_crash/preprocessing
python "$P/build_partition.py" --mesh /path/to/mesh_5617.npz \
    --regularized /path/to/regularized.npz --elements /path/to/shared_mesh.h5 \
    --output ./from_labels --compare

python "$P/build_partition.py" --mesh /path/to/mesh_5617.npz \
    --regularized /path/to/regularized.npz --normals /path/to/reference_normals.h5 \
    --parent-only --output ./parent
```

The parent step verifies its entire archive. Use `./parent/parent_mesh.npz`
as `--mesh` in the final merge. Keep these as two separate processes.
In the verified Windows x86-64 environment, the parent step used NumPy
2.4.4 with `OPENBLAS_CORETYPE=Haswell` and `OPENBLAS_NUM_THREADS=1`.
The final merge used NumPy 2.5.3 with the default CPU kernel and two
OpenBLAS threads. Set variables before starting Python. The CPU kernel
affects rounding in the principal-axis projection. A different backend
changed one final local coordinate by about 3.73e-9 without changing
ownership. ZIP compression and platform headers can also change archive
hashes. The downstream vehicle graph builder requires the exact mesh hash.

### Reproduce the earlier response-weighted candidate

[build_candidate.py](../preprocessing/build_candidate.py) uses the historical training
trajectory, the initial mesh and wheel groups, with the settings in
[candidate_config.json](candidate_config.json). The source directory
contains `toyota_manifest.json`, `wheel_training_groups.npz` and the mesh
specified in that manifest. For this replay, the `--data` directory also
needs `shared_mesh.h5` with `nodes/ids` and the shell, solid and beam
element node indices. The reference CPU run used Python 3.11,
NumPy 2.3.2, h5py 3.16.0 and PyMetis 2025.2.2.

```bash
P=examples/vehicle_crash/preprocessing
python "$P/build_candidate.py" --source /path/to/source \
    --data /path/to/training_hdf5 --formulation legacy --output ./candidate.npy
python "$P/build_candidate.py" --source /path/to/source \
    --data /path/to/training_hdf5 --formulation relative --output ./relative.npy
```

For historical reproduction, the vehicle CLI defaults to `legacy`.
Use `relative` for the precision experiment. Each mode checks separate
response and candidate SHA-256 values before writing any labels. Install the
[optional METIS backend](../../../docs/api/models/MezSolver.rst#optional-dependencies)
from [requirements-metis.txt](../requirements-metis.txt) first.

Both commands stop at the automatic partition and write a single
`.npy` vector. Use that vector to study the cuts. Exact replay from
the base mesh uses the separate two-array `regularized.npz` archive.
The generic smoothing option is available for new meshes.

[api]: ../../../docs/api/models/MezSolver.rst#partition-a-finite-element-mesh
[adjust]: ../../../docs/api/models/MezSolver.rst#optional-engineering-adjustments

## Check the published catalog

Use Python 3.11 or later and NumPy. Run the commands from the repository root
with the assets in [the partition directory](README.md) available locally.
The checks require no response fields, trained weights or GPU.

```bash
P=examples/vehicle_crash/preprocessing
python "$P/verify_partition.py"
python "$P/replay_partition.py" --output old_to_new_training_region.npy
```

[replay_partition.py](../preprocessing/replay_partition.py)
builds the map from the part catalog
before reading the published overlap table. It checks all 13 asset hashes,
compares the two maps, and verifies node order, ownership, core sizes and the
physical labels. Omit `--output` to run without writing a file. When requested,
the output is a new NumPy array of 5,663 signed 32-bit integers indexed by
parent region ID. The script refuses to overwrite an existing file.

If you have the original parent mesh, use the additional check below. Supply a
path to the original archive with the SHA-256 listed at the end of this page.

```bash
python "$P/replay_partition.py" --parent /path/to/mesh_5663.npz
```

This check compares solver node IDs, parent core sizes and the region assignment
of every node. The original parent mesh gave **zero mismatches** across all
1,488,757 nodes. The saved map also matched the archived NumPy file byte for
byte. This lightweight check needs only NumPy. The independent builder above
uses the original mesh and generates the core arrays before comparison.

## Historical scripts and evidence

The table identifies the archived files by relative name and the first 12
hexadecimal digits of their SHA-256 hashes. The early programs describe the
design experiments. The replay script in this directory was written from the
recorded part assignments and checked against the original result.

| Historical file | SHA-256 prefix | Evidence |
| --- | --- | --- |
| R02 `build_partition.py` | `6da658e4042b` | Edge stretch and local rotation measurements |
| R02 `adaptive/build_partition.py` | `d13fc369ba80` | Connected components within topology owners and response-dependent budgets |
| R02 `intensity_scaled/build_intensity_partition.py` | `4b66153305f5` | Spacing correction and weighted, contiguous METIS cuts |
| `regularized.npz` | `cfa98b448a70` | Engineering-adjusted physical labels and solver IDs used to reconstruct the parent |
| R03 `data_tools/prepare_manifest.py` | `795e2b2e3908` | Validate the adjusted assignment and append the barrier regions |
| R03 `mesh_5663.npz` | `b886dd2bae7d` | Direct parent used by the R07 mesh link |
| R08 `whole_parts_5055.zip` | `c9c0aaf3df1a` | December archive with the PID catalog, old-to-new map and solver labels |
| R08 `asset_build.json` | `f63a669cb5ed` | Parent and child mesh digests, graph sizes and membership counts |

The historical shape optimizer and December merge scripts have not been
located. Tracing their source is a separate provenance task. The archived
adjusted labels, mapping and mesh files allow independent verification
of the current reconstruction. The residual decoder groups consume the
resulting partition during training.

## How the parent regions were built

On 26 November 2026, the partition design used one training trajectory at
55.1 km/h to allocate more regions to parts with strong local deformation.
The design used ten snapshots at approximately 15 ms intervals through 150 ms.
The manifest places the reference trajectory in the training split.
At prediction time the model uses the reference geometry, prescribed speed
and initial state. It does not need the design trajectory.

The historical scripts document how the candidate partition was built.

1. Measure logarithmic stretch on physical mesh edges at least 0.1 mm long.
   Exclude invalid displacements and nodes touching deleted elements. For each
   node, compute the root mean square over valid incident edges and frames.
2. Normalize by the 98th percentile of positive physical-node values, about
   0.02557. Cap the result at one. Within the same topology owner, mix 75% of
   each node's value with 25% of its neighbors' mean.
3. Give each node a weight of `spacing_weight * (1 + 320 * intensity**2.3)`.
   The spacing term reduces the effect of local mesh density. Allocate 5,593
   regions across 4,174 connected components, reserving 24 rings for the wheels.
   Start each component with one region per 16,000 nodes, rounded up. Award
   extra regions in order of weight per current region, skipping increments
   that would drive the component average below 56 nodes per region.
4. Use weighted METIS cuts within each component. The edge cost drops as the
   normalized intensities on either side diverge, so a cut is less costly
   across a sharp change in deformation.

The archived adjusted labels agree at every row with the parent
after setting barrier rows to −1. The raw physical label array has SHA-256
prefix `6db5559899dd`. The parent builder takes the original barrier group IDs
in ascending order and assigns them consecutive IDs starting at 5617. This
adds 46 training regions for the 86 barrier nodes to the 5,617 physical regions.
Use the verified parent mesh when exact boundaries matter.

## From 5,663 regions to 5,055

On 7 December 2026, the cabin merge replaced 896 parent regions with 288 whole
parts. A solver part ID (PID) determines which regions to merge. Disconnected
pieces of a selected PID stay together. Two pieces with different PIDs remain
separate even when they use the same material.

| Cabin group | Parent regions | Final regions | Final IDs | Owned nodes |
| --- | ---: | ---: | --- | ---: |
| Seats, headrests and mounts | 665 | 168 | 4697–4864 | 313,099 |
| Instrument panel and steering | 98 | 67 | 4865–4931 | 60,405 |
| Door and pillar trim | 88 | 41 | 4932–4972 | 123,538 |
| Floor, tunnel and crossmembers | 45 | 12 | 4973–4984 | 48,787 |
| Total | 896 | 288 | 4697–4984 | 545,829 |

The mapping uses zero-based IDs. For each record in
[whole_cabin_parts.json](assets/whole_cabin_parts.json), assign every entry
in `old_region_ids` to the stored `region_id`. The location and material fields
describe each part. Sorting the translated location names changes the order.
Keep the recorded IDs when rebuilding the map.

The remaining 4,697 ordinary vehicle regions keep their relative order and
occupy IDs 0–4696. Wheel IDs 5593–5616 become 4985–5008. Barrier IDs 5617–5662
become 5009–5054. The 4,767 regions outside the selected cabin retain all their
nodes. Of the 288 cabin regions, 238 already represented one part each and 50
combine multiple parent regions. The largest core, rear seat cushion foam in
region 4860, combines 63 parent regions and owns 61,262 nodes.

![Whole cabin parts and six front-left wheel rings](figures/partition-details.png)

The front-left wheel has 10,201 distinct nodes. From hub to tread, the six
rings contain 502, 920, 4,092, 1,203, 1,206 and 2,278 nodes. The other wheels
retain their own radial ordering. Use `ring_ids_by_wheel` in
[manifest.json](manifest.json) to look up each sequence.

Of the 5,009 physical regions, 1,697 contain shell faces, including 270 of
the 288 cabin regions. The renderings cannot show the full inventory of beam
and solid regions. A count of patches also gives a different picture from a
count of nodes. The median patch has three nodes, while the 158 patches with
at least 2,048 nodes contain 974,758 nodes, or 65.47% of the mesh.

## Read node and element labels

| Question | Array or file | Interpretation |
| --- | --- | --- |
| Which region owns node row `i`? | `mesh_5055.npz` → `node_patch[i]` | One training ID in 0–5054 |
| Which nodes belong to region `r`? | `core_indices[core_ptr[r]:core_ptr[r+1]]` | Zero-based indices into `node_ids` |
| Which labels are physical? | `training_region_ids.npy` | IDs 0–5008 for vehicle regions and −1 for the 46 barrier regions |
| Which part owns a node? | `owner_region` and `material_weights.json` → `region_part_id` | Look up nonnegative topology owners only |
| Which region should color a shell? | `solver_region_labels.npz` → `shell_region` | Use the shell row identified by `tri_element` |
| Which parent regions contributed? | `parent_core_overlaps.npz` | `old_core`, `new_core` and `node_count` give the mapping and sizes |

The 86 barrier nodes have training IDs but carry −1 in the physical node
labels. Topology ownership uses a separate set of 1,017 possible IDs.
All 159 nodes without a topology owner still belong to training regions.
For example, use `node_patch` to select the nodes in a training region even
if some of those nodes have `owner_region == -1`.

**Use element labels at interfaces.** Among the selected cabin shells, 431
elements have a PID-based assignment that differs from a corner-node vote.
Seven additional seat covers with null material have no primary nodes. Their
83,444 shell elements follow the supporting foam in the training view. Separate
display groups for those covers never enter the 5,055 training IDs.

## Check graph connectivity and validation coverage

The reference mesh has 3,200,850 undirected edges. Of those, 29,208 cross core
boundaries. Combining edges between the same two regions gives 1,968 region
pairs, stored as 3,936 directed links. The seam catalog selects 22,807 physical
edges across 1,486 region pairs with shell support and a shared topology owner.
Barrier contact is stored separately in 4,690 oriented pairs.

The base spatial validation panel selects 59,291 node rows across 166 regions.
Those complete regions contain 158,235 nodes. The joint panel adds 27 regions
with vehicle contact nodes, bringing its total to 193. Training recipes may
expand the base panel to cover additional decoder groups. Check which rows a
recipe scores before comparing validation results.

## Regenerate the figures

[plot_partition.py](../preprocessing/plot_partition.py) uses NumPy, SciPy, Matplotlib, Pillow
and VTK with offscreen OpenGL support. It renders the final shell triangulation
and assigns the stored element labels to the triangles.

```bash
P=examples/vehicle_crash/preprocessing
DATA=examples/vehicle_crash/vehicle_partition
python "$P/plot_partition.py" --partition "$DATA" --output "$DATA/figures"
```

## Reference hashes

The first three digests cover complete files. The final two cover contiguous
little-endian signed 32-bit arrays in solver order. See
[checksums.json](checksums.json) for all distributed asset hashes.

| Object | SHA-256 |
| --- | --- |
| Parent `mesh_5663.npz` | `b886dd2bae7d12fbfdebd09348c590127c0d85c0e1486fbb5df39f765ed4ccdb` |
| Released `mesh_5055.npz` | `0517d26faeb81fc684fd23e3b4870b0d9ee932c8fcba4cd833851143c4b501c1` |
| Replayed `old_to_new_training_region.npy` | `d00b009ebd64e5df6ccc196cca521af14213c236e06d8b8d531f1ae1943dfe07` |
| Solver `node_ids` | `3c55a20e076f77398a4bb0d9e4689a240d19e61e2d268fe18bd4e00aaf16d764` |
| Released `node_patch` | `be1ceb34c4fbc50127fac124c44eb18eaf78b3039272f38cd7b67dbd2fd63db1` |
