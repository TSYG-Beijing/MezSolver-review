MezSolver displacement models
=============================

Import the public classes from
``physicsnemo.experimental.models.MezSolver.model`` (`model.py`_).
MezSolver encodes an observed displacement field into patch tokens and
predicts nodal displacements at later times.

* `Run the model API on CPU`_ with four nodes and random weights.
* `Partition a finite-element mesh`_ automatically or apply
  `optional engineering adjustments`_ before merging parts.
* `Run the released vehicle forecast`_ with the trained weights and mesh.
* `Trace the vehicle workflow`_ for the three training scripts and their YAML files.
* `Trace the three-stage example`_ on synthetic data,
  `restore an earlier checkpoint`_ or `predict with a trained model`_.

Choose the predictor by the observations available at inference.

* **One initial field** — ``TemporalPredictor`` in `temporal.py`_ predicts
  all query times in one call. The time grid starts at zero and increases
  strictly. Use seconds and the positive ``time_scale`` from training.
* **Two observed fields** — ``OneStepPredictor`` in `one_step.py`_ advances
  the last two encoded fields by one interval. Supply both the elapsed
  interval and the next interval on nonuniform grids.

Both paths use ``PartitionAutoencoder`` in `spatial.py`_ to encode nodal
displacements as patch tokens and decode predictions in node order.

Run the model API on CPU
------------------------

Follow the `installation instructions`_ to add the experimental model
directory to the pinned PhysicsNeMo checkout and install it in your
environment. From the review repository root, run `predict_partitioned_mesh.py`_.
It uses synthetic inputs and needs no checkpoint, vehicle data or GPU.

.. code-block:: bash

    python docs/api/predict_partitioned_mesh.py

Expected output::

    Initial latent (2, 8)
    Trajectory (3, 4, 3)
    One-step forecast (4, 3)
    Strict reload reproduced all three frames

To call the models interactively, start Python in ``docs/api``. The
script's ``example_graph()`` supplies two patches with two core nodes
each. Its ``forecast_on_grid()`` follows these same three calls.

.. code-block:: python

    import torch
    from predict_partitioned_mesh import example_graph
    from physicsnemo.experimental.models.MezSolver.model import (
        OneStepPredictor, PartitionAutoencoder, TemporalPredictor,
    )

    graph = example_graph()
    spatial = PartitionAutoencoder(part_count=2, latent_dims=(4, 2, 2)).eval()
    temporal = TemporalPredictor(latent_dim=spatial.latent_dim, part_count=2).eval()
    times = torch.tensor([0.0, 0.01, 0.03])
    with torch.inference_mode():
        initial = spatial.encode(graph)                          # (2, 8)
        states = temporal(
            initial, graph["patch_features"], graph["patch_part_index"],
            graph["region_edge_index"], times, time_scale=0.03,
        )                                                        # (3, 2, 8)
        trajectory = spatial.decode_frames(graph, states, frame_batch_size=2)
        print(tuple(trajectory.shape))                           # (3, 4, 3)

Each patch contributes one token. Halo nodes participate in message
passing, while only core nodes contribute to pooling. At time zero
``states[0]`` equals ``initial`` exactly. Decoding that state gives an
autoencoder reconstruction. Use ``graph["q"]`` when you need the exact
observed field. The decoded axes are time, node and Cartesian component.

For a separate one-step forecast, supply another observation at 0.01 s.
Continue in the same session. The following call forecasts 0.03 s.

.. code-block:: python

    one_step = OneStepPredictor(latent_dim=spatial.latent_dim, part_count=2).eval()
    observed = graph["q"].clone()
    observed[:, 0] = torch.tensor([0.0, 0.01, 0.02, 0.03])
    with torch.inference_mode():
        current = spatial.encode({**graph, "q": observed})
        next_state = one_step(
            initial, current, graph["patch_features"], graph["patch_part_index"],
            dt_previous=0.01, dt_next=0.02, time_reference=0.015, current_time=0.01,
        )
        print(tuple(spatial.decode(graph, next_state).shape))     # (4, 3)

Run the released vehicle forecast
---------------------------------

From the review repository root, choose a new extraction directory and
an unused output file. `download_assets.py`_ fetches the archive from
``MezSolver_carcrash_test-v3`` and verifies its checksum before extraction.
Follow ``ENVIRONMENT.md`` inside the extracted folder for its dependencies.

.. code-block:: bash

    V=examples/vehicle_crash/inference
    BUNDLE="$PWD/MezSolver_carcrash_test"
    python "$V/download_assets.py" --output "$BUNDLE"
    python "$V/verify_release.py" --bundle "$BUNDLE"
    python "$V/inference.py" --bundle "$BUNDLE" --bundled-model --device cpu --check
    python "$V/inference.py" --bundle "$BUNDLE" --bundled-model --device cpu --out prediction.npz

`inference.py`_ verifies the package and starts its ``predict.py`` in a
fresh process. ``--check`` loads the networks and checks node assignments
without forecasting. Inspect the printed module paths for
``PartAutoencoder`` and ``TemporalPredictor``. The ``--bundled-model``
option selects the verified v3 snapshot in that process only. Use it when
the installed model includes the newer shape checks. Without this flag the
v3 runtime requires the installed model files to match the archive, or uses
the bundled copy if the experimental model is absent.

The `vehicle example`_ adds three residual branches and a geometry
corrector to the shared predictors. Its input is a single initial state
at 46.7 km/h. Read the output from the repository root.

.. code-block:: python

    import numpy as np

    with np.load("prediction.npz", allow_pickle=False) as forecast:
        displacement = forecast["displacement_mm"]
        node_ids = forecast["node_ids"]
        times = forecast["times_s"]
        print(displacement.shape)  # (30, 1488757, 3)
        print(times[-1], node_ids[0], displacement[-1, 0])

Row ``j`` of each frame corresponds to the solver ID ``node_ids[j]``.
The 30 output frames cover 5 to 150 ms. ``times_s`` stores seconds.

For the four-thread CPU reference environment, run the following
optional regression check. It compares all five arrays, including the
solver node order, with the original English release. This is an exact
bitwise check. Other platforms and GPU kernels can round differently.

.. code-block:: bash

    python "$V/verify_release.py" --prediction prediction.npz

Restore an earlier checkpoint
------------------------------

Use the saved constructor arguments and load the state dictionaries with
``strict=True``. For example, after running the CPU `training recipe`_,
execute this weight check in the generic example directory for its
Stage 2 ``best.pt``.

.. code-block:: python

    import torch
    from physicsnemo.experimental.models.MezSolver.model import (
        PartitionAutoencoder, TemporalPredictor,
    )

    ck = torch.load("runs/stage2/best.pt", map_location="cpu", weights_only=True)
    spatial = PartitionAutoencoder(**ck["ae_kwargs"]).eval()
    temporal = TemporalPredictor(**ck["dynamics_kwargs"]).eval()
    spatial.load_state_dict(ck["ae_state"], strict=True)
    temporal.load_state_dict(ck["dynamics_state"], strict=True)

For actual predictions, keep the training mesh, part order, normalization
and time reference with the weights. `Predict with a trained model`_
shows how to restore these settings and the optional Stage 3 corrector.
The vehicle release also needs its decoder groups, slot map and branch
weights. Use the vehicle commands above to restore the complete ensemble.

For a training restart, use the run's original source revision and worker
count. The training scripts check recorded source hashes on resume. Moving
training modules changes those hashes.

Native layers and checkpoint keys
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* ``physicsnemo.nn.Mlp`` builds the SiLU networks for the predictors,
  contact gate, detail readout and vehicle extensions. The model retains
  the original layer indices, including the three linear layers of the
  residual decoder. The ``FCLayer`` adapter in `layers.py`_ also accepts
  older flat linear keys such as ``node_input.0.weight``.
* ``physicsnemo.nn.FourierPositionalEmbedding`` encodes local XYZ in
  `spatial.py`_ and scaled time in `temporal.py`_. The defaults are four
  spatial bands and six temporal bands. Set ``fourier_frequencies=0``
  on the corresponding model to omit its sinusoidal channels. The time
  features still include scaled time and its square. Keep the saved
  ``fourier_bands`` and ``time_bands`` entries when restoring weights.

If strict loading reports missing keys or shape mismatches, check the
saved architecture and group order. Older Transformer checkpoints require
their original temporal implementation.

Partition a finite-element mesh
-------------------------------

Run `partition_mesh.py`_ on CPU to compare an automatic partition with a
single boundary edit. Both paths merge a whole part and label the same
two elements. The example runs without vehicle data or PyMetis.

.. code-block:: bash

    python docs/api/partition_mesh.py

Expected output::

    Automatic training cores 6
    Automatic element regions [3, 1]
    Adjusted training cores 6
    Adjusted element regions [3, 2]

Automatic partition
~~~~~~~~~~~~~~~~~~~

Start from node coordinates and distinct, undirected finite-element
edges. Each row of ``edges`` contains two zero-based row offsets into
``xyz``. Pass the labels from ``adaptive_partition`` directly to
``partition_mesh`` to run without a label file.

.. code-block:: python

    import numpy as np
    from physicsnemo.experimental.models.MezSolver.preprocessing import (
        AdaptiveConfig, adaptive_partition, assign_element_regions, partition_mesh,
    )

    xyz = np.array([[x, y, 0] for y in range(2) for x in range(6)] + [[6, 0, 0]])
    edges = np.array(
        [(i, i + 1) for i in range(12) if i % 6 != 5]
        + [(i, i + 6) for i in range(6)]
    )
    wall = xyz[:, 0] == 6
    pid = np.where(xyz[:, 0] < 2, 17, 23)
    pid[wall] = -1
    band = np.where(xyz[:, 0] == 5, 42, -1)
    source = adaptive_partition(
        xyz, edges, n_regions=6, owner=pid, wall=wall, reserved=band,
        config=AdaptiveConfig(method="tree"),
    )
    reserved = np.unique(source[band >= 0])
    layout = partition_mesh(
        source, edges, part_ids=pid, whole_parts=[17],
        reserved_regions=reserved,
        auxiliary_groups=np.where(wall, 9, -1),
    )
    elements = assign_element_regions(
        [[0, 1, 7, 6], [2, 3, 9, 8]], source,
        region_map=layout.old_to_new,
        part_ids=[17, 23], part_regions=layout.part_regions,
    )
    rows = layout.core_indices[layout.core_ptr[0]:layout.core_ptr[1]]

Optional engineering adjustments
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

To follow a structural boundary, edit the physical labels before merging
parts. In the strip above, move solver node 103 (row 3) into its neighbor's
region within part 23. Both affected regions remain connected. The second
element changes from a tied vote to a three-to-one majority. The first
element stays in the merged part.

Continue with the arrays above. The synthetic solver IDs start at 100.
For a real mesh, use the original solver IDs in mesh row order.

.. code-block:: python

    node_ids = np.arange(100, 100 + len(xyz))
    adjusted = source.copy()
    adjusted[3] = source[2]
    updated = partition_mesh(
        adjusted, edges, part_ids=pid, whole_parts=[17],
        reserved_regions=reserved,
        auxiliary_groups=np.where(wall, 9, -1),
    )
    updated_elements = assign_element_regions(
        [[0, 1, 7, 6], [2, 3, 9, 8]], adjusted,
        region_map=updated.old_to_new,
        part_ids=[17, 23], part_regions=updated.part_regions,
    )
    np.testing.assert_array_equal(elements, [3, 1])
    np.testing.assert_array_equal(updated_elements, [3, 2])

For edits in a separate tool, export the candidate with
``np.savez_compressed("candidate.npz", node_ids=node_ids, node_region=source)``.
Save the edited assignments to a new file with the same two fields.
In `partition_mesh.py`_, replace the synthetic edit and temporary file
with ``adjusted = read_adjusted_labels("adjusted.npz", node_ids, source, reserved)``.
This helper belongs to the example.

* Verify the solver IDs and row order against the mesh. Keep one integer
  label per node and use ``-1`` only for auxiliary nodes.
* For a boundary-only edit, keep the same set of IDs and preserve all
  reserved memberships. Check connectivity and part boundaries for your
  application. The generic merge permits disconnected whole parts.
* Use the same edited vector for the core merge and the element vote.
  Refresh any cached features or graph data that depend on the partition.

Choose a partition strategy
~~~~~~~~~~~~~~~~~~~~~~~~~~~

1. **Create candidate regions.** ``adaptive_partition`` in `adaptive.py`_
   separates topology owners, finds connected components and distributes
   a physical region budget by mesh spacing and optional response weights.
   The default tree backend uses NumPy. Select ``method="metis"`` with
   PyMetis for weighted cuts. Supply ``reserved`` to keep prescribed bands
   intact. Each band counts toward the budget. Wall nodes get -1.
2. **Optionally use a training trajectory.** Compute
   ``response = nodal_stretch(xyz, edges, displacement, valid=mask)``
   with displacements of shape (T, N, 3) and a boolean (T, N) mask.
   Pass ``response=response`` to the candidate builder. Exclude invalid
   and deleted nodes. Use training data only. Omit this step for a
   geometry-only partition. The default ``formulation="relative"`` computes
   the change of each edge from endpoint displacement differences in
   float64. It returns one float32 RMS log stretch per node. A uniform
   translation leaves every edge unchanged. The ``"legacy"`` formulation
   preserves absolute-coordinate rounding for historical digests.
   See the `vehicle replay`_ and `optional dependencies`_ for the two
   reproducibility checks and the PyMetis version used for the example.
3. **Assign a unique core.** ``partition_mesh`` in `partition.py`_ accepts
   either these labels or an existing partition. Each selected PID must
   cover complete parent cores. Use a compatible ``owner`` during the cut.
   The output order is ordinary cores, whole parts in the supplied order,
   reserved cores, then auxiliary groups. Merges change the final count.
4. **Label elements.** ``assign_element_regions`` in `element_labels.py`_
   votes over distinct physical corners in the source partition, resolves
   ties by smallest label, remaps the result and applies whole-part PID
   overrides. The example uses contiguous source labels. For sparse labels,
   first map physical IDs to their row offsets in ``layout.parent_ids``.
5. **Refresh an existing encoder cache.** ``rebuild_partition_features``
   in `partition_features.py`_ takes the parent mesh, ``layout.node_patch``,
   ``layout.core_ptr``, ``layout.core_indices``, per-node ``normal_areas``
   and ``min_coherence``. It recomputes local principal axes and surface
   moments while retaining the coordinate frames of unchanged cores.

Inspect the result
~~~~~~~~~~~~~~~~~~

``layout.mesh_fields()`` returns five NumPy arrays in training order.
``node_patch`` indexes the unique core of every node. ``core_ptr`` and
``core_indices`` give the nodes in each core. ``region_ptr`` and
``region_neighbors`` give the directed adjacency of the collapsed graph.
``layout.node_region`` marks auxiliary nodes with -1. Save the five fields
with ``np.savez_compressed("partition.npz", **layout.mesh_fields())``.

Keep core ownership separate from multi-region geometry membership.
``topology_ptr`` and ``topology_indices`` in the static graph example can
describe both sides of a shared interface even though ``node_patch``
contains only one ID per node.

Build a finite-element graph on CPU
-----------------------------------

Use the model's `preprocessing package`_ on an **undeformed** mesh. This
step builds a static graph for geometric correction and supervision. The
patch encoder still uses its own core and halo batches. A graph archive
does not replace the encoder input, partition, or training trajectories.

Run `preprocess_partitioned_mesh.py`_ after installing the model package.
The example constructs two triangles and two shared interface nodes,
writes a temporary graph pair, reloads it and checks every array.

.. code-block:: bash

    python docs/api/preprocess_partitioned_mesh.py

Expected output::

    edges (5, 2)
    quad (1, 4)
    shared (4, 4)
    static (4, 14)

For a persistent output, run this example from a writable directory.
Choose a new output path each time.

.. code-block:: python

    import numpy as np
    from physicsnemo.experimental.models.MezSolver.preprocessing import (
        TopologyConfig, TopologyGroup, build_face_adjacency,
        build_mesh_topology, edge_csr, load_mesh_topology,
    )

    xyz = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, -1, 0.2]],
                   dtype=np.float32)
    faces = build_face_adjacency(
        xyz, triangles=[[0, 1, 2], [1, 0, 3]],
        part_ids=[7, 7], element_ids=[20, 21],
    )
    mesh = dict(
        xyz=xyz,
        topology_ptr=[0, 2, 4, 5, 6],
        topology_indices=[10, 11, 10, 11, 10, 11],
        **edge_csr(4, [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3]]),
    )
    graph = build_mesh_topology(
        mesh, faces,
        groups=[TopologyGroup("panel", region_ids=[10, 11], part_ids=[7])],
        config=TopologyConfig(coordinate_scale=(1, 1, 0.2)),
    )
    graph.save("topology")
    restored = load_mesh_topology("topology")
    print(restored.arrays["quad"])  # [[0 1 2 3]]

Adapt the inputs
~~~~~~~~~~~~~~~~

* **Node order.** Each row of ``xyz`` is a solver node. Connectivity uses
  zero-based row offsets. Supply optional ``node_ids`` for original integer
  labels and a boolean ``wall`` mask to exclude boundary nodes from edges.
  Pass the same mask when building faces.
* **Surface.** ``build_face_adjacency`` in `faces.py`_ matches triangles of
  distinct elements of the same part. It rejects nonmanifold edges, degenerate
  triangles and diagonals within one element. Map redundant skin part IDs to
  supporting solids with ``skin_to_solids``. For an edge-only mesh, omit
  ``faces`` when calling ``build_mesh_topology``.
* **Physical edges.** ``edge_csr`` in `connectivity.py`_ accepts one copy of
  each undirected edge. Alternatively supply reciprocal ``edge_ptr`` and
  ``neighbors`` directly in compressed sparse row (CSR) form. With
  ``edge_flags``, the default masks are 1 for solid, 2 for shell and 4 for
  exclusion. Configure the masks for another encoding. Omit the flag array
  to use all non-collapsed physical edges without shell preference.
* **Regions.** Offsets ``topology_ptr[i:i+2]`` delimit node ``i``'s region
  IDs in ``topology_indices``. Omit both for one region. Nodes may have zero,
  one or multiple memberships. The example puts nodes 0 and 1 in both 10
  and 11, giving four shared rows. Group definitions control feature
  channels and counters, separately from the decomposition into patches.

Read the output
~~~~~~~~~~~~~~~

``build_mesh_topology`` in `topology.py`_ produces a ``MeshTopology``.
Its ``arrays`` dictionary preserves the following order in ``graph.npz``.

* ``x``, ``group``, ``wall`` hold the reference coordinates and node labels.
* ``edges``, ``internal``, ``eg`` store each physical edge once, its common
  region flag and group. ``quad`` and ``fg`` store hinges and part groups.
  Each hinge ``(u, v, a, b)`` spans triangles ``(u, v, a)`` and ``(v, u, b)``.
* ``shared`` starts each row with a shared node, followed by neighbors on
  one side, padded with -1. ``sg`` and ``region`` identify the group and
  side. Unsupported sides contribute to ``missing_sides``.
* ``cols`` and ``weight`` hold neighbor offsets and nonnegative weights.
  The kernel reduces local first-moment drift with ridge regularization.
  Rows with fewer than two usable neighbors have zero weights. The other
  rows sum to one. Ignore zero-weight padding.
* ``static`` has 13 base channels plus one per configured group. The order
  is scaled coordinates, normalized mean length and degree, drift vector
  and magnitude, shared and surface flags, group indicators, normalized
  membership count and a single-region subsurface flag. Later groups take
  precedence on overlaps. Keep scales and channel order fixed for a trained
  model.

``MeshTopology.save`` and ``load_mesh_topology`` in `graph I/O`_ write and
check ``graph.json``. It records the archive SHA-256, node ordering and
statistics. Pass optional ``mesh_sha256`` and ``faces_sha256`` to record
verified input file digests when building and to check them on reload.
Saving requires a filesystem with hard links and refuses existing outputs.

Trace the three-stage example
-----------------------------

In ``examples/structural_mechanics/MezSolver``, run `train.py`_ with
``--stage all`` or select one stage at a time. Keep the mesh, normalization,
part vocabulary and split fixed across stages. Use ``--output-dir`` for the
root of an all-stage run or ``--output`` for a single stage.

1. **Spatial training** — ``--stage 1`` uses `spatial_training.py`_ and
   the `spatial recipe`_. Its call to ``build_models()`` in `spatial_objective.py`_
   constructs the autoencoder and the auxiliary one-step predictor.
   In the same file, ``training_loss()`` combines reconstruction and
   one-step supervision.
2. **Trajectory training** — ``--stage 2`` loads the `temporal recipe`_.
   In `temporal_training.py`_, ``load_models()`` restores the autoencoder
   from ``runs/stage1/best.pt``, freezes it and initializes a separate
   ``TemporalPredictor``. Only Stage 1 uses the one-step predictor.
3. **Joint refinement** — ``--stage 3`` loads the `joint recipe`_ and
   restores both models from ``runs/stage2/best.pt``. The default updates
   the decoder and temporal model while keeping the encoder frozen.
   The supplied recipe also enables the correction network.

The installed model provides patch assembly in `graph.py`_,
``tensor_batch()`` and ``predict_trajectory()`` in `trajectory.py`_,
and deformation losses in `physical_losses.py`_. The masked losses use
``physicsnemo.metrics.general.mse.mse`` with binary validity weights.

Both examples use the dataset reader in `data.py`_, the Stage 1 settings
in `spatial_config.py`_ and the training objective in `spatial_objective.py`_.
These modules live in ``examples/structural_mechanics/MezSolver/mezsolver_training``.
Keep both example directories for vehicle training. The launcher copies the
shared modules into the run directory and verifies their hashes on resume.
Run ``python -m mezsolver_training.scan_check`` from the structural mechanics
example directory to test the optional fused CUDA scan and its gradients.

For custom inputs, see the `data format`_. The `training recipe`_ covers
configuration overrides and multi-GPU runs.

Stages 2 and 3 of the generic example use `temporal_objective.py`_ for
supervision. They share ``predict_trajectory()`` in `trajectory.py`_
with the vehicle residual cache and the independent release evaluation.
It reads the initial field, calls ``ae.encode()``, evolves the patch tokens
with ``dynamics.forward_known()`` and calls ``ae.decode_frames()`` for
requested positive times. If frame zero is requested, the helper returns
the supplied observation exactly. Directly decoding the initial latent
instead gives an autoencoder reconstruction. Pass ``frames=None`` for all
frames or a nonempty sequence of integer indices in ``[0, len(times))``.
The returned order matches the request, including repeated indices.

Predict with a trained model
----------------------------

From the repository root, create a small dataset with `generate_data.py`_,
train on CPU, score the held-out case and export the selected checkpoint.
Use fresh data, training and export directories.

.. code-block:: bash

    cd examples/structural_mechanics/MezSolver
    python generate_data.py --output demo_data
    python train.py --stage all
    python evaluate.py --manifest demo_data/manifest.json \
        --checkpoint runs/stage3/best.pt --split test --full-mesh \
        --output runs/stage3/test_components.json
    python export.py --checkpoint runs/stage3/best.pt --output exported_stage3

The trainer selects ``best.pt`` by validation score. `export.py`_
writes the native ``.mdlus`` modules, time settings and any correction
assets. For an older ``.mdlus`` export, load with the concrete model
class, such as ``PartitionAutoencoder.from_checkpoint(path)``. This
selects the current class even if the stored module path has changed.
Run the Python below from the same example directory. Load the
bundle before building the graph so the dataset can set the halo depth
for the restored models.

.. code-block:: python

    import numpy as np
    import torch
    from mezsolver_training.data import PartitionedDisplacementDataset
    from displacement.prediction_bundle import load_trajectory_bundle
    from physicsnemo.experimental.models.MezSolver.training.trajectory import predict_trajectory

    with PartitionedDisplacementDataset("demo_data/manifest.json", "val") as data:
        ae, dynamics, correction = load_trajectory_bundle("exported_stage3", data)
        case = data.case_ids[0]
        graph = data.graph_batch(case, np.arange(data.patch_count))
        with torch.inference_mode():
            q, _, _ = predict_trajectory(
                ae, dynamics, data, case, graph, "cpu", correction=correction
            )
        mm = q * torch.as_tensor(data.std) + torch.as_tensor(data.mean)
        node_ids = data.mesh["node_ids"][graph["output_nodes"]]
        print(mm.shape, node_ids.shape)

For this synthetic validation case, ``mm`` has shape ``(5, 192, 3)``.
The three axes are time, decoded node and Cartesian component in
millimetres. ``node_ids[j]`` identifies the original mesh node for
``mm[:, j, :]``. See `data.py`_ for graph assembly, `prediction_bundle.py`_
for checkpoint loading and `evaluate.py`_ for error metrics.

Further API details
-------------------

**Spatial features and decoder reuse** — `spatial.py`_
    ``encode_nodes()`` exposes node features before pooling.
    ``prepare_decoder()`` computes static features and
    ``prepare_decoder_context()`` builds a reusable ``DecoderContext``.
    Rebuild it if the graph order, weights, device or precision changes.

**Part-specific decoding** — `part_decoder.py`_ and `spatial_detail.py`_
    ``PartAutoencoder.specialize()`` creates a head for each named group.
    Preserve group order between training and prediction. Call ``extend()``
    before device transfer to add detail channels to a 128-channel model.
    Compute ``geometry_slots()`` on the reference mesh and call
    ``add_routes()`` on each NumPy graph before conversion to tensors.
    ``SpatialDetail.routed_latents()`` selects detail features for decoding.

**Temporal integration** — `temporal.py`_, `one_step.py`_ and `selective_scan.py`_
    Call the predictors directly to validate inputs. Both expose
    ``forward_known()`` for already validated inputs. The temporal predictor
    checks shapes, dtypes and devices on this path. Supply a host scalar for
    ``time_scale`` and, when available, a floating-point ``region_in_degree``
    vector of shape ``(patch_count,)`` on the latent device. The caller
    validates index bounds and time values before GPU execution. The state-space
    implementation provides ``affine_scan()`` and
    ``SelectiveStateSpaceBlock.bind_scan_kernel()`` for backend selection.

**Physical correction** — `correction.py`_
    ``DynamicsCorrectionNetwork`` and ``contact_gap_mm()`` use displacements,
    reference positions and clearances in millimetres. Contact indices
    refer to decoded rows. The fixed pairs and normals approximate contact
    at selected nodes and do not capture sliding surface contact.

.. _installation instructions: ../../../README.md#install-the-models
.. _vehicle example: ../../../examples/vehicle_crash/README.md#run-the-released-model
.. _download_assets.py: ../../../examples/vehicle_crash/inference/download_assets.py
.. _inference.py: ../../../examples/vehicle_crash/inference/inference.py
.. _partition_mesh.py: ../partition_mesh.py
.. _adaptive.py: ../../../physicsnemo/experimental/models/MezSolver/preprocessing/adaptive.py
.. _vehicle replay: ../../../examples/vehicle_crash/vehicle_partition/PARTITIONING.md#stretch-precision-and-replay
.. _optional dependencies: ../../optional-dependencies.md
.. _partition.py: ../../../physicsnemo/experimental/models/MezSolver/preprocessing/partition.py
.. _element_labels.py: ../../../physicsnemo/experimental/models/MezSolver/preprocessing/element_labels.py
.. _partition_features.py: ../../../physicsnemo/experimental/models/MezSolver/preprocessing/partition_features.py
.. _preprocessing package: ../../../physicsnemo/experimental/models/MezSolver/preprocessing/__init__.py
.. _preprocess_partitioned_mesh.py: ../preprocess_partitioned_mesh.py
.. _faces.py: ../../../physicsnemo/experimental/models/MezSolver/preprocessing/faces.py
.. _connectivity.py: ../../../physicsnemo/experimental/models/MezSolver/preprocessing/connectivity.py
.. _topology.py: ../../../physicsnemo/experimental/models/MezSolver/preprocessing/topology.py
.. _graph I/O: ../../../physicsnemo/experimental/models/MezSolver/preprocessing/io.py
.. _predict_partitioned_mesh.py: ../predict_partitioned_mesh.py
.. _training recipe: ../../../examples/structural_mechanics/MezSolver/README.md
.. _data format: ../../../examples/structural_mechanics/MezSolver/DATA_FORMAT.md
.. _model.py: ../../../physicsnemo/experimental/models/MezSolver/model.py
.. _layers.py: ../../../physicsnemo/experimental/models/MezSolver/layers.py
.. _spatial.py: ../../../physicsnemo/experimental/models/MezSolver/spatial.py
.. _temporal.py: ../../../physicsnemo/experimental/models/MezSolver/temporal.py
.. _one_step.py: ../../../physicsnemo/experimental/models/MezSolver/one_step.py
.. _part_decoder.py: ../../../physicsnemo/experimental/models/MezSolver/part_decoder.py
.. _spatial_detail.py: ../../../physicsnemo/experimental/models/MezSolver/spatial_detail.py
.. _selective_scan.py: ../../../physicsnemo/experimental/models/MezSolver/selective_scan.py
.. _correction.py: ../../../physicsnemo/experimental/models/MezSolver/correction.py
.. _generate_data.py: ../../../examples/structural_mechanics/MezSolver/generate_data.py
.. _train.py: ../../../examples/structural_mechanics/MezSolver/train.py
.. _spatial_training.py: ../../../examples/structural_mechanics/MezSolver/displacement/spatial_training.py
.. _spatial recipe: ../../../examples/structural_mechanics/MezSolver/config/stage_1.yaml
.. _temporal recipe: ../../../examples/structural_mechanics/MezSolver/config/stage_2.yaml
.. _joint recipe: ../../../examples/structural_mechanics/MezSolver/config/stage_3.yaml
.. _export.py: ../../../examples/structural_mechanics/MezSolver/export.py
.. _evaluate.py: ../../../examples/structural_mechanics/MezSolver/evaluate.py
.. _spatial_config.py: ../../../examples/structural_mechanics/MezSolver/mezsolver_training/spatial_config.py
.. _spatial_objective.py: ../../../examples/structural_mechanics/MezSolver/mezsolver_training/spatial_objective.py
.. _trajectory.py: ../../../physicsnemo/experimental/models/MezSolver/training/trajectory.py
.. _temporal_training.py: ../../../examples/structural_mechanics/MezSolver/displacement/temporal_training.py
.. _temporal_objective.py: ../../../examples/structural_mechanics/MezSolver/displacement/temporal_objective.py
.. _data.py: ../../../examples/structural_mechanics/MezSolver/mezsolver_training/data.py
.. _graph.py: ../../../physicsnemo/experimental/models/MezSolver/preprocessing/graph.py
.. _physical_losses.py: ../../../physicsnemo/experimental/models/MezSolver/training/physical_losses.py
.. _prediction_bundle.py: ../../../examples/structural_mechanics/MezSolver/displacement/prediction_bundle.py

Trace the vehicle workflow
--------------------------

Use `run_all.py`_ for the complete vehicle workflow from random
initialization. The three stage scripts live alongside the launcher in
``examples/vehicle_crash/training``, with one YAML file per stage in
``training/config``. To inspect a stage without a GPU or training data,
run its preview from the repository root.

.. code-block:: bash

    T=examples/vehicle_crash/training
    python "$T/train_stage_1.py" --num-gpus 2 --dry-run
    python "$T/train_stage_2.py" --num-gpus 2 --dry-run
    python "$T/train_stage_3.py" --num-gpus 2 --dry-run

1. **Spatial autoencoder** — `vehicle train_stage_1.py`_ reads the
   top-level schedule, seed and loss weights in `stage_1.yaml`_. It
   calls ``build_grouped_models()`` in
   `vehicle part_decoder.py`_. The adapter passes ``group_names`` and
   ``detail=True`` to ``PartAutoencoder``. The auxiliary head wraps
   ``OneStepPredictor`` in `enhanced_step.py`_. The shared spatial loss
   uses only the 128 base channels on compact patches and all 256 channels
   on large patches. The trainer accumulates gradients in
   ``accumulate_graphs()``. The `vehicle validation code`_ scores both
   reconstruction and one-step prediction, then applies wheel-group weights.
2. **Temporal evolution** — `vehicle train_stage_2.py`_ reads the
   ``training`` and ``model`` sections of `stage_2.yaml`_.
   In `encode_backbone.py`_, ``load_base()`` restores the
   selected spatial model. The encoder caches the training trajectories
   and just frame zero of each validation case. The Stage 2 trainer creates
   ``TemporalPredictor`` directly from the model settings in ``run()``.
   Its ``Forecast.forward()`` calls
   ``forward_known()`` for the time grid. Sampled panels use
   ``prepare_decoder_context()`` and ``decode_frames()`` for nodal supervision.
3. **Residuals and refinement** — `vehicle train_stage_3.py`_ reads
   `stage_3.yaml`_. It calls `train_branch.py`_ for each branch in
   ``residual`` (``fullA``, ``fullB``, ``fullC``), `train_joint.py`_ for
   joint fine-tuning and `train_geo.py`_ for geometry correction.
   Each of the ``joint`` and ``geometry`` sections has its own ``training``
   and ``objective`` settings. Both `cache_rollouts.py`_ and
   `predict_release.py`_ use ``rollout()``, which checks that predictions
   use no observed responses after frame zero.

Configure vehicle training on one or more GPUs
-----------------------------------------------

Run `run_all.py`_ once from the repository root on a Linux host with CUDA
PyTorch, NCCL, the installed model package and a matching Mamba extension.
The launcher selects all visible GPUs by default. Set ``NUM_GPUS`` or
pass ``--num-gpus`` to select fewer workers. The command-line value takes
precedence. The launcher respects ``CUDA_VISIBLE_DEVICES``.

.. code-block:: bash

    RECIPE=examples/vehicle_crash/training
    python "$RECIPE/run_all.py" --num-gpus 2 --cache-workers 4 --dry-run
    python "$RECIPE/run_all.py" preflight --num-gpus 2
    python "$RECIPE/run_all.py" --num-gpus 2 --checkpoint-encoder \
        --cache-device cpu --output-dir "$PWD/runs/car-2gpu" --work-dir /scratch/car-2gpu

The preview works on CPU. The probe runs the selective scan and checks its
gradients on each GPU, then verifies an NCCL all-reduce. It needs no mesh
or trajectories. The last command needs the `vehicle training inputs`_
and two unused directories. A successful probe does not guarantee that
training will fit in GPU or host memory.

The `field cache`_ prepares training and validation fields on the CPU
while Stage 1 runs. ``--cache-workers auto`` uses up to eight available
CPUs. Supply a positive integer to limit concurrent reads independently
of GPU count. To inspect progress from a second terminal, run
``python "$RECIPE/run_all.py" progress --output-dir "$PWD/runs/car-2gpu"``.
The report reads the saved settings and logs without starting workers.

To stop between stages, start a separate run with the commands below.
Edit all three YAML files before Stage 1. It saves a snapshot of the
scripts, configuration and topology in the output directory. Keep both
directories until all stages finish. Stages 2 and 3 read the original
worker count and work directory from ``logs/launcher.json`` and check
the previous stage's checkpoint before training.

.. code-block:: bash

    T=examples/vehicle_crash/training
    RUN="$PWD/runs/car-staged"
    python "$T/train_stage_1.py" --num-gpus 2 --checkpoint-encoder \
        --cache-device cpu --output-dir "$RUN" --work-dir /scratch/car-staged
    python "$T/train_stage_2.py" --output-dir "$RUN"
    python "$T/train_stage_3.py" --output-dir "$RUN"

``--global-batch-size auto`` uses eight real samples per optimizer update
for one to eight GPUs and one sample per GPU on larger hosts.
`accumulation_plan()`_ computes the gradient weights. For example, two
workers each process four graphs in the spatial trainer or four cases in
the temporal trainer. Three workers use three rounds with 3, 3 and 2 real
samples. Zero-weight workers join the final synchronization. Choose
``--global-batch-size workers`` for one round, or specify an integer at
least as large as the worker count. Later refinement stages have their
own schedules. Changing worker count can change the final metrics.

``--precision auto`` selects FP32 if any selected GPU lacks native BF16.
``--cache-device auto`` checks GPU memory before allocating large caches.
``--cache-device cpu`` keeps these fields on the host. The spatial encoder
can recompute activations with ``--checkpoint-encoder``. See the
`GPU configuration guide`_ for memory tradeoffs and restart rules.

.. _vehicle training inputs: ../../../examples/vehicle_crash/README.md#prepare-the-example
.. _accumulation_plan(): ../../../examples/vehicle_crash/training/engine/execution.py
.. _GPU configuration guide: ../../../examples/vehicle_crash/training/README.md#check-your-gpus

Reconstruct the vehicle partition
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Training and inference can use the published 5,055-region mesh directly.
The `partition reconstruction guide`_ lists the external inputs and
numeric environments for exact replay. `build_candidate.py`_ uses ten
training snapshots to reproduce the automatic 5,617-region candidate.

The vehicle example uses the engineering-adjusted physical assignments
in ``regularized.npz``. The archive contains ``node_ids`` and ``node_region``
in solver order. To rebuild the parent, pair it with the original base
mesh and reference normals. The example checks the archive hash. For
custom labels use `optional engineering adjustments`_ above.

.. code-block:: bash

    P=examples/vehicle_crash/preprocessing
    python "$P/build_partition.py" --mesh /path/to/mesh_5617.npz \
        --regularized /path/to/regularized.npz \
        --normals /path/to/reference_normals.h5 --parent-only --output ./parent

Use the resulting ``./parent/parent_mesh.npz`` or an existing verified
5,663-region parent as ``--mesh`` below. For byte-level replay, switch to
the merge environment in the `partition reconstruction guide`_ before
running this second command. `build_partition.py`_ derives
the whole-part merge from primary ownership and the ordered PID list.
It reconstructs physical and training labels, element groups, the region
graph and encoder features before loading the published arrays for
comparison. The training cache and reference surface are separate inputs
to the static graph builder.

.. code-block:: bash

    P=examples/vehicle_crash/preprocessing
    python "$P/build_partition.py" --mesh ./parent/parent_mesh.npz \
        --elements /path/to/shared_mesh.h5 --normals /path/to/reference_normals.h5 \
        --output ./repartitioned --strict-bytes

.. _partition reconstruction guide: ../../../examples/vehicle_crash/vehicle_partition/PARTITIONING.md#rebuild-the-training-mesh
.. _build_candidate.py: ../../../examples/vehicle_crash/preprocessing/build_candidate.py
.. _build_partition.py: ../../../examples/vehicle_crash/preprocessing/build_partition.py

Rebuild the vehicle graph offline
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

`build_topology.py`_ calls the same model API with `vehicle settings`_.
The two input routes below require local copies of the matching reference
data. The public partition alone lacks the complete solid surface.
For training with the released mesh, the `verified downloader`_ supplies
the finished graph without those additional inputs.

.. code-block:: bash

    V=examples/vehicle_crash/preprocessing
    python "$V/build_topology.py" --surface /path/to/mesh.npz --output ./rebuilt
    python "$V/download_topology.py" --offline --output ./rebuilt

Use ``--faces /path/to/faces12.npz`` in place of ``--surface`` to reuse
verified hinges. The adapter reads the partition's mesh cache, checks
solver ordering and verifies both output files against the release before
publishing the requested directory. Pass ``--topology-dir ./rebuilt --offline``
to the vehicle training launcher. The adapter is specific to the reference
vehicle. For another mesh use the general API above with your own geometry,
group definitions and scales.

.. _build_topology.py: ../../../examples/vehicle_crash/preprocessing/build_topology.py
.. _vehicle settings: ../../../examples/vehicle_crash/topology_config.json
.. _verified downloader: ../../../examples/vehicle_crash/README.md#static-topology

.. _run_all.py: ../../../examples/vehicle_crash/training/run_all.py
.. _vehicle train_stage_1.py: ../../../examples/vehicle_crash/training/train_stage_1.py
.. _vehicle train_stage_2.py: ../../../examples/vehicle_crash/training/train_stage_2.py
.. _vehicle train_stage_3.py: ../../../examples/vehicle_crash/training/train_stage_3.py
.. _stage_1.yaml: ../../../examples/vehicle_crash/training/config/stage_1.yaml
.. _stage_2.yaml: ../../../examples/vehicle_crash/training/config/stage_2.yaml
.. _stage_3.yaml: ../../../examples/vehicle_crash/training/config/stage_3.yaml
.. _vehicle validation code: ../../../examples/vehicle_crash/training/engine/validation.py
.. _field cache: ../../../examples/vehicle_crash/training/engine/field_cache.py
.. _cache_rollouts.py: ../../../examples/vehicle_crash/training/residual/cache_rollouts.py
.. _vehicle part_decoder.py: ../../../examples/vehicle_crash/training/engine/part_decoder.py
.. _enhanced_step.py: ../../../examples/vehicle_crash/training/engine/enhanced_step.py
.. _encode_backbone.py: ../../../examples/vehicle_crash/training/engine/encode_backbone.py
.. _train_branch.py: ../../../examples/vehicle_crash/training/residual/train_branch.py
.. _train_joint.py: ../../../examples/vehicle_crash/training/joint/train_joint.py
.. _train_geo.py: ../../../examples/vehicle_crash/training/geometry/train_geo.py
.. _predict_release.py: ../../../examples/vehicle_crash/training/engine/predict_release.py
