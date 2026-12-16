Partitioned mesh displacement models
====================================

Import the models from `model.py`_. Run `predict_partitioned_mesh.py`_ to
see both prediction paths, or follow the `training recipe`_ to fit and
export a model on a synthetic mesh.

.. code-block:: python

    from physicsnemo.experimental.models.partitioned_mesh.model import (
        OneStepPredictor,
        PartitionAutoencoder,
        TemporalPredictor,
    )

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

Follow the `installation instructions`_, then run this command from the
repository root. The script creates a four-node graph and initializes
random weights. It checks tensor shapes and finite values without any
dataset or checkpoint.

.. code-block:: bash

    python docs/api/predict_partitioned_mesh.py

Expected output::

    Initial latent (2, 8)
    Trajectory (3, 4, 3)
    One-step forecast (4, 3)

The script's ``example_graph()`` defines the input tensors. Its ``main()``
shows the calls below for two patches with eight latent channels each.

1. ``spatial.encode(graph)`` returns one token per patch. Halo rows
   participate in message passing. Only core rows contribute to pooling.
2. ``temporal(...)`` preserves the initial latent at time zero and
   returns a tensor ordered by time, patch and latent channel.
   ``spatial.decode_frames(graph, states)`` returns three displacement
   components per requested node at each time.
3. For a separate single-step forecast, encode a second observation,
   call ``one_step(...)`` with both states and pass the result to
   ``spatial.decode(graph, next_state)``.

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
    from physicsnemo.experimental.models.partitioned_mesh.preprocessing import (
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

All three entry points live in
``examples/structural_mechanics/partitioned_mesh_displacement``.
Keep the mesh, normalization, part vocabulary and split fixed across stages.

1. **Spatial training** — `train_stage_1.py`_ calls ``build_models()`` in
   `objective.py`_ to construct the autoencoder and the auxiliary one-step
   predictor. In the same file, ``training_loss()`` combines reconstruction
   and one-step supervision.
2. **Trajectory training** — `train_stage_2.py`_ calls ``main(2)`` in
   `temporal_training.py`_. Its ``load_models()`` restores the autoencoder
   from ``runs/stage1/best.pt``, freezes it and initializes a separate
   ``TemporalPredictor``. The one-step predictor is only used in Stage 1.
3. **Joint refinement** — `train_stage_3.py`_ calls ``main(3)`` in
   `temporal_training.py`_. The same loader restores both models from
   ``runs/stage2/best.pt``. The default updates the decoder and temporal
   model while keeping the encoder frozen. The supplied Stage 3 recipe
   also enables the correction network.

Stages 2 and 3 share ``predict_trajectory()`` in `temporal_objective.py`_.
It reads the initial field, calls ``ae.encode()``, evolves the patch tokens
with ``dynamics.forward_known()`` and calls ``ae.decode_frames()`` for
requested positive times. If frame zero is requested, the helper returns
the supplied observation exactly. Directly decoding the initial latent
instead gives an autoencoder reconstruction.

Predict with a trained model
----------------------------

From the repository root, run the CPU recipes in a fresh example directory.
The `data format`_ describes the mesh, graph and case files for other datasets.

.. code-block:: bash

    cd examples/structural_mechanics/partitioned_mesh_displacement
    python make_synthetic_data.py --output demo_data
    python train_stage_1.py --config conf/stage1.yaml
    python train_stage_2.py --config conf/stage2.yaml
    python train_stage_3.py --config conf/stage3.yaml
    python export_models.py --checkpoint runs/stage3/best.pt --output exported_stage3

The trainer selects ``best.pt`` by validation score. `export_models.py`_
writes the native ``.mdlus`` modules, time settings and any correction
assets. Run the Python below from the same example directory. Load the
bundle before building the graph so the dataset can set the halo depth
for the restored models.

.. code-block:: python

    import numpy as np
    import torch
    from displacement.data import PartitionedDisplacementDataset
    from displacement.prediction_bundle import load_trajectory_bundle
    from displacement.temporal_objective import predict_trajectory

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
for checkpoint loading and `evaluate_components.py`_ for error metrics.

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
    ``forward_known()`` for already validated inputs. The state-space
    implementation provides ``affine_scan()`` and
    ``SelectiveStateSpaceBlock.bind_scan_kernel()`` for backend selection.

**Physical correction** — `correction.py`_
    ``DynamicsCorrectionNetwork`` and ``contact_gap_mm()`` use displacements,
    reference positions and clearances in millimetres. Contact indices
    refer to decoded rows. The fixed pairs and normals approximate contact
    at selected nodes and do not capture sliding surface contact.

.. _installation instructions: ../../../examples/structural_mechanics/partitioned_mesh_displacement/README.md#run-all-three-stages-on-cpu
.. _preprocessing package: ../../../physicsnemo/experimental/models/partitioned_mesh/preprocessing/__init__.py
.. _preprocess_partitioned_mesh.py: ../preprocess_partitioned_mesh.py
.. _faces.py: ../../../physicsnemo/experimental/models/partitioned_mesh/preprocessing/faces.py
.. _connectivity.py: ../../../physicsnemo/experimental/models/partitioned_mesh/preprocessing/connectivity.py
.. _topology.py: ../../../physicsnemo/experimental/models/partitioned_mesh/preprocessing/topology.py
.. _graph I/O: ../../../physicsnemo/experimental/models/partitioned_mesh/preprocessing/io.py
.. _predict_partitioned_mesh.py: ../predict_partitioned_mesh.py
.. _training recipe: ../../../examples/structural_mechanics/partitioned_mesh_displacement/README.md
.. _data format: ../../../examples/structural_mechanics/partitioned_mesh_displacement/DATA_FORMAT.md
.. _model.py: ../../../physicsnemo/experimental/models/partitioned_mesh/model.py
.. _spatial.py: ../../../physicsnemo/experimental/models/partitioned_mesh/spatial.py
.. _temporal.py: ../../../physicsnemo/experimental/models/partitioned_mesh/temporal.py
.. _one_step.py: ../../../physicsnemo/experimental/models/partitioned_mesh/one_step.py
.. _part_decoder.py: ../../../physicsnemo/experimental/models/partitioned_mesh/part_decoder.py
.. _spatial_detail.py: ../../../physicsnemo/experimental/models/partitioned_mesh/spatial_detail.py
.. _selective_scan.py: ../../../physicsnemo/experimental/models/partitioned_mesh/selective_scan.py
.. _correction.py: ../../../physicsnemo/experimental/models/partitioned_mesh/correction.py
.. _train_stage_1.py: ../../../examples/structural_mechanics/partitioned_mesh_displacement/train_stage_1.py
.. _train_stage_2.py: ../../../examples/structural_mechanics/partitioned_mesh_displacement/train_stage_2.py
.. _train_stage_3.py: ../../../examples/structural_mechanics/partitioned_mesh_displacement/train_stage_3.py
.. _export_models.py: ../../../examples/structural_mechanics/partitioned_mesh_displacement/export_models.py
.. _evaluate_components.py: ../../../examples/structural_mechanics/partitioned_mesh_displacement/evaluate_components.py
.. _objective.py: ../../../examples/structural_mechanics/partitioned_mesh_displacement/displacement/objective.py
.. _temporal_training.py: ../../../examples/structural_mechanics/partitioned_mesh_displacement/displacement/temporal_training.py
.. _temporal_objective.py: ../../../examples/structural_mechanics/partitioned_mesh_displacement/displacement/temporal_objective.py
.. _data.py: ../../../examples/structural_mechanics/partitioned_mesh_displacement/displacement/data.py
.. _prediction_bundle.py: ../../../examples/structural_mechanics/partitioned_mesh_displacement/displacement/prediction_bundle.py

Trace the vehicle workflow
--------------------------

The vehicle example shares the model API and has its own training sequence.

1. `train.py`_ selects the inputs, devices and run directory.
   `pipeline.py`_ lists the commands in execution order, including the
   residual branches, joint refinement and geometry correction.
2. The `vehicle spatial trainer`_ calls ``build_grouped_models()`` in
   `vehicle part_decoder.py`_. It specializes the spatial decoder by part and
   pairs it with ``EnhancedOneStepPredictor`` in `enhanced_step.py`_.
3. `backbone11.py`_ restores the spatial model in ``load_base()`` and
   constructs ``TemporalPredictor`` in ``new_dynamics()``. See
   ``Forecast.forward()`` in `temporal11.py`_ for the temporal call and
   `inference1214.py`_ for the selected ensemble's prediction path.

Rebuild the vehicle graph offline
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

`build_topology.py`_ calls the same model API with `vehicle settings`_.
The two input routes below require local copies of the matching reference
data. The public partition alone lacks the complete solid surface.
For training with the released mesh, the `verified downloader`_ supplies
the finished graph without those additional inputs.

.. code-block:: bash

    V=examples/vehicle_crash
    python "$V/build_topology.py" --surface /path/to/mesh.npz --output ./rebuilt
    python "$V/download_topology.py" --offline --output ./rebuilt

Use ``--faces /path/to/faces12.npz`` in place of ``--surface`` to reuse
verified hinges. The adapter reads the partition's mesh cache, checks
solver ordering and verifies both output files against the release before
publishing the requested directory. Pass ``--topology-dir ./rebuilt --offline``
to the vehicle training launcher. The adapter is specific to the reference
vehicle. For another mesh use the general API above with your own geometry,
group definitions and scales.

.. _build_topology.py: ../../../examples/vehicle_crash/build_topology.py
.. _vehicle settings: ../../../examples/vehicle_crash/topology_config.json
.. _verified downloader: ../../../examples/vehicle_crash/README.md#static-topology

.. _train.py: ../../../examples/vehicle_crash/branch_decoder/recipes/MezSolver_carcrash_test/train.py
.. _pipeline.py: ../../../examples/vehicle_crash/branch_decoder/recipes/MezSolver_carcrash_test/pipeline.py
.. _vehicle spatial trainer: ../../../examples/vehicle_crash/branch_decoder/recipes/MezSolver_carcrash_test/training/train_stage_1.py
.. _vehicle part_decoder.py: ../../../examples/vehicle_crash/branch_decoder/recipes/MezSolver_carcrash_test/training/displacement/part_decoder.py
.. _enhanced_step.py: ../../../examples/vehicle_crash/branch_decoder/recipes/MezSolver_carcrash_test/training/displacement/enhanced_step.py
.. _backbone11.py: ../../../examples/vehicle_crash/branch_decoder/recipes/MezSolver_carcrash_test/backbone11.py
.. _temporal11.py: ../../../examples/vehicle_crash/branch_decoder/recipes/MezSolver_carcrash_test/temporal11.py
.. _inference1214.py: ../../../examples/vehicle_crash/branch_decoder/recipes/MezSolver_carcrash_test/inference1214.py
