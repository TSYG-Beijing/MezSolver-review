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

.. _train.py: ../../../examples/vehicle_crash/branch_decoder/recipes/MezSolver_carcrash_test/train.py
.. _pipeline.py: ../../../examples/vehicle_crash/branch_decoder/recipes/MezSolver_carcrash_test/pipeline.py
.. _vehicle spatial trainer: ../../../examples/vehicle_crash/branch_decoder/recipes/MezSolver_carcrash_test/training/train_stage_1.py
.. _vehicle part_decoder.py: ../../../examples/vehicle_crash/branch_decoder/recipes/MezSolver_carcrash_test/training/displacement/part_decoder.py
.. _enhanced_step.py: ../../../examples/vehicle_crash/branch_decoder/recipes/MezSolver_carcrash_test/training/displacement/enhanced_step.py
.. _backbone11.py: ../../../examples/vehicle_crash/branch_decoder/recipes/MezSolver_carcrash_test/backbone11.py
.. _temporal11.py: ../../../examples/vehicle_crash/branch_decoder/recipes/MezSolver_carcrash_test/temporal11.py
.. _inference1214.py: ../../../examples/vehicle_crash/branch_decoder/recipes/MezSolver_carcrash_test/inference1214.py
