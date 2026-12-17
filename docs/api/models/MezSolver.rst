MezSolver displacement models
=============================

MezSolver encodes an observed displacement field into patch tokens,
evolves the tokens in time and decodes nodal displacements. The vehicle
workflow predicts the first 150 ms of a frontal impact from frame zero.

* `Run the released vehicle forecast`_ to use the trained ensemble.
* See the `model interface`_ for tensor shapes and prediction methods.
* `Partition a finite-element mesh`_, apply `optional engineering adjustments`_
  and `build a finite-element graph on CPU`_.
* `Trace the vehicle workflow`_ from each YAML file to the training code.
* `Configure vehicle training on one or more GPUs`_ or
  `restore an earlier checkpoint`_.

Install MezSolver
-----------------

Follow the `installation instructions`_ in MezSolver-review to copy the
model into a fresh checkout of PhysicsNeMo at ``f894513`` and install it
in an isolated Python environment. Run the commands below from the
MezSolver-review root. The default tree partitioner and PyTorch parallel
scan work on CPU.

Optional dependencies
~~~~~~~~~~~~~~~~~~~~~

The vehicle example keeps `requirements.txt`_, `requirements-mamba.txt`_
and `requirements-metis.txt`_ in ``examples/vehicle_crash``. Install only
the extensions needed for your application.

* **Weighted cuts.** ``AdaptiveConfig(method="metis")`` needs PyMetis.
  The historical candidate used PyMetis 2025.2.2. Loading the published
  partition needs no METIS. On Windows, building that version from
  source requires a C++ toolchain.
* **Fused selective scan.** Vehicle training requires Linux, CUDA PyTorch,
  NCCL and a matching CUDA toolkit. Install PyTorch and the build
  requirements before building Mamba without isolation.

.. code-block:: bash

    V=examples/vehicle_crash

    # Weighted graph partitioning, if required
    python -m pip install -r "$V/requirements-metis.txt"

    # Fused scan and device check for vehicle training on Linux
    python -m pip install --no-build-isolation -r "$V/requirements-mamba.txt"
    python "$V/training/run_all.py" preflight --num-gpus 1

See the `optional dependency guide`_ for the PhysicsNeMo metadata patch
and `vehicle training inputs`_ for the mesh, HDF5 files and masks.

Model interface
---------------

Import model classes from ``physicsnemo.experimental.models.MezSolver.model``
(`model.py`_). Let ``P`` denote the number of patches including context,
``L`` the latent width, ``D`` the number of decoded nodes and ``T`` the
number of query times.

**Encode the observed field** — `spatial.py`_
    ``PartitionAutoencoder.encode(batch)`` maps node displacements
    ``q`` of shape ``(V, 3)`` and the graph inputs to ``(P, L)``.
    The graph covers ``V`` core and halo nodes. Halo nodes participate in
    message passing. Only core nodes contribute directly to pooling.
    Provide enough context for ``message_layers`` node hops and
    ``region_layers`` patch hops. The `vehicle part_decoder.py`_ adapter
    adds decoder routing to the graph assembled by `data.py`_ and `graph.py`_.

**Predict a trajectory from one observation** — `temporal.py`_
    Call ``TemporalPredictor`` with the initial tokens, ``patch_features``,
    ``patch_part_index``, directed ``region_edge_index`` of shape ``(2, E)``,
    ``times`` and ``time_scale``. The time grid starts at zero and increases
    strictly. Use a positive scale in the same units as the time grid.
    The result has shape ``(T, P, L)`` and its first slice equals the initial
    tokens. The vehicle uses seconds. See ``Forecast.forward()`` in
    `vehicle train_stage_2.py`_ for the training call.

**Advance two observations by one interval** — `one_step.py`_
    ``OneStepPredictor`` takes previous and current tokens, patch features,
    part indices, the elapsed interval ``dt_previous``, the requested
    interval ``dt_next`` and ``time_reference``. Supply ``current_time``
    when needed. It returns the next ``(P, L)`` tokens. The vehicle uses
    this predictor for auxiliary supervision in Stage 1 (`enhanced_step.py`_).

**Decode the result** — `trajectory.py`_
    ``decode(batch, latent)`` returns ``(D, 3)`` and
    ``decode_frames(batch, latents)`` returns ``(T, D, 3)``.
    Decoding the initial tokens produces a reconstruction.
    ``predict_trajectory()`` preserves the supplied observation at frame
    zero and decodes the requested positive times. Pass ``frames=None``
    for all frames or a nonempty sequence of integer frame indices in
    ``[0, T)``. The output preserves the requested order and repetitions.

In `cache_rollouts.py`_, ``rollout()`` calls ``predict_trajectory()``
for frames 1 through 30. It converts normalized displacement to millimetres
with the dataset standard deviation and mean, then scatters the results
into mesh order using ``graph["output_nodes"]``. It checks that the only
response read from the dataset is frame zero.

Further API details
~~~~~~~~~~~~~~~~~~~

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

Run the released vehicle forecast
---------------------------------

Use Python 3.11 or newer and a compatible PyTorch installation. From the
repository root, select a new directory and an unused output file.
`download_assets.py`_ pins the v4 archive and checks SHA-256 before
extraction. For offline use, pass the downloaded ZIP with ``--archive``.

.. code-block:: bash

    V=examples/vehicle_crash/inference
    BUNDLE="$PWD/MezSolver-v4"
    python "$V/download_assets.py" --output "$BUNDLE"
    python "$V/verify_release.py" --bundle "$BUNDLE" --model "$BUNDLE/model"
    python "$V/verify_release.py" --benchmark docs/benchmarks/yaris-1214/metrics-v4
    python -m pip install nvidia-physicsnemo==2.2.2 numpy h5py jaxtyping packaging omegaconf
    python "$V/inference.py" --bundle "$BUNDLE" --device cpu --check
    python "$V/inference.py" --bundle "$BUNDLE" --device cpu --threads 4 --out prediction.npz

The `vehicle example`_ uses the eight-GPU reproduction
``MezSolver_carcrash_test-v4``. `inference.py`_ verifies the package
before launching the bundled predictor. It loads the matching model
snapshot automatically. The installed PhysicsNeMo package remains
unchanged. The ``--check`` option loads the backbone, three residual
branches and geometry corrector and checks their mesh bindings.
For Linux GPU inference, install a compatible CUDA build of PyTorch
and `requirements-mamba.txt`_, then select ``--device cuda``.

The sample at 46.7 km/h contains only the initial state. The forecast
covers 30 query times from 5 to 150 ms over 1,488,757 nodes.
Read the arrays from the repository root.

.. code-block:: python

    import numpy as np

    with np.load("prediction.npz", allow_pickle=False) as forecast:
        displacement = forecast["displacement_mm"]
        node_ids = forecast["node_ids"]
        times = forecast["times_s"]
        print(displacement.shape)  # (30, 1488757, 3)
        print(times[-1], node_ids[0], displacement[-1, 0])
        print(forecast["speed_kmh"], forecast["release_sha"])

Row ``j`` corresponds to solver ID ``node_ids[j]``. Times are in seconds,
displacements in millimetres and speed in km/h. The release digest
identifies the frozen model. The following optional checks compare the
packaged Python modules with this checkout and the five output arrays
with the four-thread CPU reference.

.. code-block:: bash

    python "$V/verify_release.py" --bundle "$BUNDLE" \
        --compare-source physicsnemo/experimental/models/MezSolver
    python "$V/verify_release.py" --prediction prediction.npz

For CUDA output, add ``--prediction-device cuda`` to the prediction check.
The comparison is bitwise. Library versions, hardware and execution
settings may affect the result. The separate benchmark command uses
`verify_release.py`_ to recompute seven metrics per split from the archived
validation and test statistics for 720 frames. The
`v4 reproduction report`_ explains these results. Repeating the full
evaluation requires the external finite element data.
Use ``--release v3`` with the historical comparison records.

Restore an earlier checkpoint
-----------------------------

For a vehicle checkpoint, follow ``load_backbone()`` in `cache_rollouts.py`_.
It verifies the checkpoint and parent digests and the dataset signature.

1. ``spatial_model()`` in `vehicle part_decoder.py`_ reads ``ae_kwargs``
   and ``specialist_spec`` to select ``PartitionAutoencoder`` or
   ``PartAutoencoder``. It restores ``ae_state`` with ``strict=True``.
2. Build ``TemporalPredictor`` with ``dynamics_kwargs``, load
   ``dynamics_state`` with ``strict=True`` and select the scan backend.
3. Keep the mesh, part order, normalization and time reference from
   training. The complete vehicle ensemble also requires the decoder
   groups, slot map, branch weights and geometry corrector. Follow
   `run the released vehicle forecast`_ for the packaged ensemble.

For an earlier native ``.mdlus`` export, call ``from_checkpoint(path)`` on
the concrete model class used for that export. To resume training, use
the original run's saved launcher, worker count and matching installed
model. The launcher verifies source hashes before continuing.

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

Start with coordinates ``xyz`` of shape ``(N, 3)`` in solver order.
Each row in ``edges`` contains two zero-based node row indices.
Use distinct undirected edges for the candidate partition. The
`preprocessing package`_ exports the following functions. The vehicle
calls them in `build_candidate.py`_ and `build_partition.py`_.

Choose a partition strategy
~~~~~~~~~~~~~~~~~~~~~~~~~~~

1. **Choose the cut weights.** For a geometry-only partition, use mesh
   spacing alone. To weight the cuts by deformation, first compute
   ``nodal_stretch(xyz, edges, displacement, valid=mask)`` in `adaptive.py`_
   using training data only. Supply displacements of shape ``(T, N, 3)``
   and a boolean ``(T, N)`` mask that excludes invalid and deleted nodes.

   The default ``formulation="relative"`` uses float64 reference edges and
   differences in endpoint displacement. It returns one float32 RMS log
   stretch per node. A uniform translation leaves every edge unchanged.
   The ``"legacy"`` formulation preserves absolute-coordinate rounding for
   historical digests. See the `vehicle replay`_ for both precision checks.
2. **Create candidate regions.** ``adaptive_partition(xyz, edges, n_regions)``
   separates connected components and distributes the physical region
   budget. Use ``owner`` to separate topology owners, ``response`` for
   optional stretch weights and ``reserved`` for prescribed bands. Each band
   counts toward ``n_regions``. Nodes in ``wall`` receive a label of -1.
   The default tree backend uses NumPy. For weighted METIS cuts, pass
   ``config=AdaptiveConfig(method="metis")`` after installing the
   `optional dependencies`_.
3. **Assign a unique core.** ``layout = partition_mesh(labels, edges)``
   in `partition.py`_ accepts the candidate or existing labels. Supply
   ``auxiliary_groups`` for nodes labelled -1. To merge whole parts, pass
   per-node ``part_ids`` and ordered ``whole_parts``. Each selected part ID
   (PID) must cover complete parent cores. The output order is ordinary
   cores, whole parts, ``reserved_regions`` and auxiliary groups. Merges
   change the final count.
4. **Label elements.** ``assign_element_regions`` in `element_labels.py`_
   votes over distinct physical corners in the source partition, resolves
   ties by smallest label, remaps the result and applies whole-part PID
   overrides. The vehicle uses compact source labels. For sparse labels,
   first map physical IDs to their row offsets in ``layout.parent_ids``.
5. **Refresh an existing encoder cache.** ``rebuild_partition_features``
   in `partition_features.py`_ takes the parent mesh, ``layout.node_patch``,
   ``layout.core_ptr``, ``layout.core_indices``, per-node ``normal_areas``
   and ``min_coherence``. It recomputes local principal axes and surface
   moments while retaining the coordinate frames of unchanged cores.

Optional engineering adjustments
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

To align regions with structural boundaries, edit the physical labels
after ``adaptive_partition()`` and before ``partition_mesh()``. Keep the
automatic candidate and adjusted labels separately. The vehicle replay
uses ``regularized.npz`` as an independent input. The automatic candidate
alone cannot reproduce the adjusted mesh.

* Store ``node_ids`` and ``node_region`` in solver order. Verify the IDs
  against the reference mesh. Supply one integer label per node and
  reserve -1 for auxiliary nodes.
* For boundary changes, retain the physical label set and all reserved
  memberships. Check connectivity and part boundaries. Whole-part
  merging permits disconnected parts.
* Use the same adjusted labels for the core merge and the element vote.
  Vote on parent labels before applying ``layout.old_to_new`` and
  ``layout.part_regions``. Refresh cached features and graph data that
  depend on the partition.

See `reconstruct the vehicle partition`_ for the reference inputs and
validation steps.

Inspect the result
~~~~~~~~~~~~~~~~~~

``layout.mesh_fields()`` returns five NumPy arrays in training order.
``node_patch`` indexes the unique core of every node. ``core_ptr`` and
``core_indices`` give the nodes in each core. ``region_ptr`` and
``region_neighbors`` give the directed adjacency of the collapsed graph.
``layout.node_region`` marks auxiliary nodes with -1. Save the five fields
with ``np.savez_compressed("partition.npz", **layout.mesh_fields())``.

Keep core ownership separate from multi-region geometry membership.
``topology_ptr`` and ``topology_indices`` in the static graph can
describe both sides of a shared interface even though ``node_patch``
contains only one ID per node.

Build a finite-element graph on CPU
-----------------------------------

Use the model's `preprocessing package`_ on an **undeformed** mesh. This
step builds a static graph for geometric correction and supervision. The
patch encoder still uses its own core and halo batches. A graph archive
does not replace the encoder input, partition, or training trajectories.

Call ``build_mesh_topology(mesh, faces, groups=groups, config=config)``
with a mesh mapping, optional surface adjacency, an ordered sequence of
``TopologyGroup`` definitions and a ``TopologyConfig``. See `build_topology.py`_
for the vehicle inputs and `rebuild the vehicle graph offline`_ for the
reference commands.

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
  one or multiple memberships. Group definitions control feature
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

Trace the vehicle workflow
--------------------------

Use `run_all.py`_ for the complete vehicle workflow from random
initialization. The three stage scripts live alongside the launcher in
``examples/vehicle_crash/training``, with one YAML file per stage in
``training/config``. To inspect a stage without a GPU or training data,
run the configuration and model checks followed by the individual
stage previews from the repository root.

.. code-block:: bash

    T=examples/vehicle_crash/training
    python "$T/run_all.py" check
    python "$T/train_stage_1.py" --num-gpus 2 --dry-run
    python "$T/train_stage_2.py" --num-gpus 2 --dry-run
    python "$T/train_stage_3.py" --num-gpus 2 --dry-run

The launcher copies the training helpers in
``examples/vehicle_crash/training/mezsolver_training`` into each run and
records their hashes. `config.py`_ handles command-line arguments and YAML,
`spatial_config.py`_ defines spatial settings and `data.py`_ reads HDF5
trajectories. The installed model provides deformation losses in
`physical_losses.py`_.

1. **Spatial autoencoder** — `vehicle train_stage_1.py`_ reads the
   top-level schedule, seed and loss weights in `stage_1.yaml`_. It
   calls ``build_grouped_models()`` in
   `vehicle part_decoder.py`_. The adapter passes ``group_names`` and
   ``detail=True`` to ``PartAutoencoder``. The auxiliary head wraps
   ``OneStepPredictor`` in `enhanced_step.py`_. ``Stage1Objective`` in
   `objective.py`_ calls ``sampled_training_loss()`` in `spatial_objective.py`_.
   The spatial loss uses the 128 base channels on compact patches and all
   256 channels on large patches. The trainer accumulates gradients in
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
----------------------------------------------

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

Reconstruct the vehicle partition
---------------------------------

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

Rebuild the vehicle graph offline
---------------------------------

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

.. _installation instructions: ../../../README.md#install-the-models
.. _optional dependency guide: ../../optional-dependencies.md
.. _vehicle example: ../../../examples/vehicle_crash/README.md#run-the-released-model
.. _download_assets.py: ../../../examples/vehicle_crash/inference/download_assets.py
.. _inference.py: ../../../examples/vehicle_crash/inference/inference.py
.. _v4 reproduction report: ../../benchmarks/yaris-1214/reproduction-v4.md
.. _verify_release.py: ../../../examples/vehicle_crash/inference/verify_release.py
.. _adaptive.py: ../../../physicsnemo/experimental/models/MezSolver/preprocessing/adaptive.py
.. _vehicle replay: ../../../examples/vehicle_crash/vehicle_partition/PARTITIONING.md#stretch-precision-and-replay
.. _partition.py: ../../../physicsnemo/experimental/models/MezSolver/preprocessing/partition.py
.. _element_labels.py: ../../../physicsnemo/experimental/models/MezSolver/preprocessing/element_labels.py
.. _partition_features.py: ../../../physicsnemo/experimental/models/MezSolver/preprocessing/partition_features.py
.. _preprocessing package: ../../../physicsnemo/experimental/models/MezSolver/preprocessing/__init__.py
.. _faces.py: ../../../physicsnemo/experimental/models/MezSolver/preprocessing/faces.py
.. _connectivity.py: ../../../physicsnemo/experimental/models/MezSolver/preprocessing/connectivity.py
.. _topology.py: ../../../physicsnemo/experimental/models/MezSolver/preprocessing/topology.py
.. _graph I/O: ../../../physicsnemo/experimental/models/MezSolver/preprocessing/io.py
.. _model.py: ../../../physicsnemo/experimental/models/MezSolver/model.py
.. _layers.py: ../../../physicsnemo/experimental/models/MezSolver/layers.py
.. _spatial.py: ../../../physicsnemo/experimental/models/MezSolver/spatial.py
.. _temporal.py: ../../../physicsnemo/experimental/models/MezSolver/temporal.py
.. _one_step.py: ../../../physicsnemo/experimental/models/MezSolver/one_step.py
.. _part_decoder.py: ../../../physicsnemo/experimental/models/MezSolver/part_decoder.py
.. _spatial_detail.py: ../../../physicsnemo/experimental/models/MezSolver/spatial_detail.py
.. _selective_scan.py: ../../../physicsnemo/experimental/models/MezSolver/selective_scan.py
.. _correction.py: ../../../physicsnemo/experimental/models/MezSolver/correction.py
.. _spatial_config.py: ../../../examples/vehicle_crash/training/mezsolver_training/spatial_config.py
.. _spatial_objective.py: ../../../examples/vehicle_crash/training/mezsolver_training/spatial_objective.py
.. _trajectory.py: ../../../physicsnemo/experimental/models/MezSolver/training/trajectory.py
.. _data.py: ../../../examples/vehicle_crash/training/mezsolver_training/data.py
.. _graph.py: ../../../physicsnemo/experimental/models/MezSolver/preprocessing/graph.py
.. _physical_losses.py: ../../../physicsnemo/experimental/models/MezSolver/training/physical_losses.py
.. _vehicle training inputs: ../../../examples/vehicle_crash/README.md#prepare-the-example
.. _accumulation_plan(): ../../../examples/vehicle_crash/training/engine/execution.py
.. _GPU configuration guide: ../../../examples/vehicle_crash/training/README.md#check-your-gpus
.. _partition reconstruction guide: ../../../examples/vehicle_crash/vehicle_partition/PARTITIONING.md#rebuild-the-training-mesh
.. _build_candidate.py: ../../../examples/vehicle_crash/preprocessing/build_candidate.py
.. _build_partition.py: ../../../examples/vehicle_crash/preprocessing/build_partition.py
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
.. _requirements.txt: ../../../examples/vehicle_crash/requirements.txt
.. _requirements-mamba.txt: ../../../examples/vehicle_crash/requirements-mamba.txt
.. _requirements-metis.txt: ../../../examples/vehicle_crash/requirements-metis.txt
.. _config.py: ../../../examples/vehicle_crash/training/mezsolver_training/config.py
.. _objective.py: ../../../examples/vehicle_crash/training/engine/objective.py
