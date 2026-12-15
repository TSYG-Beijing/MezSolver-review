Partitioned mesh displacement models
====================================

.. currentmodule:: physicsnemo.experimental.models.partitioned_mesh.model

These experimental models predict three displacement components at selected
nodes of an unstructured mesh. Each patch owns a disjoint core of nodes.
Additional halo rows participate in local message passing. The encoder pools
only core nodes and exchanges the resulting tokens over the patch graph.
The decoder maps patch tokens back to nodes in the requested order.

Choose a predictor according to the observations available at inference.
:class:`OneStepPredictor` advances two observed latent fields by one physical
time interval. :class:`TemporalPredictor` takes a single initial field and
predicts all requested times on a strictly increasing grid starting at zero.
Neither predictor needs a future displacement target as input.

Predict a trajectory
--------------------

This CPU example uses two patches, two nodes per patch and three query times.
The zero-valued features illustrate the input shapes. The randomly initialized
weights produce no calibrated physical prediction.

.. code-block:: python

    import torch
    from physicsnemo.experimental.models.partitioned_mesh.model import (
        PartitionAutoencoder,
        TemporalPredictor,
    )

    patch = torch.tensor([0, 0, 1, 1])
    graph = {
        "node_static": torch.zeros(4, 12),
        "q": torch.zeros(4, 3),
        "edge_index": torch.tensor([[0, 1, 2, 3], [1, 0, 3, 2]]),
        "edge_attr": torch.zeros(4, 6),
        "node_patch": patch,
        "core_mask": torch.ones(4, dtype=torch.bool),
        "pool_coordinate": torch.tensor([-0.5, 0.5, -0.5, 0.5]),
        "patch_features": torch.zeros(2, 17),
        "patch_part_index": torch.tensor([0, 1]),
        "region_edge_index": torch.tensor([[0, 1], [1, 0]]),
        "decode_index": torch.arange(4),
        "decode_patch": patch,
    }
    spatial = PartitionAutoencoder(part_count=2, latent_dims=(4, 2, 2)).eval()
    temporal = TemporalPredictor(latent_dim=spatial.latent_dim, part_count=2).eval()
    times = torch.tensor([0.0, 0.01, 0.03])  # seconds
    with torch.inference_mode():
        initial = spatial.encode(graph)
        trajectory = temporal(
            initial,
            graph["patch_features"],
            graph["patch_part_index"],
            graph["region_edge_index"],
            times,
            time_scale=0.03,
        )
        displacement = spatial.decode_frames(graph, trajectory, frame_batch_size=2)
        torch.testing.assert_close(trajectory[0], initial)
        assert displacement.shape == (3, 4, 3)

For a real mesh, include enough halo nodes for the local message-passing
depth and enough neighboring patches for each regional exchange. Use the
same normalization and categorical part vocabulary throughout training
and inference. The initial latent is exact at time zero. Decoded displacement
can still differ from the input because the autoencoder reconstructs it.
For physical errors, undo response normalization before comparing fields.

The recipe in ``examples/structural_mechanics/partitioned_mesh_displacement``
trains the spatial model, freezes it while fitting temporal dynamics and
optionally tunes the spatial decoder and temporal predictor together.
Use ``model.save(path)`` and ``physicsnemo.Module.from_checkpoint(path)``
for native checkpoints. Save the graph construction and normalization
settings alongside the weights.

Spatial encoding and decoding
-----------------------------

.. autoclass:: PartitionAutoencoder
   :show-inheritance:
   :members: encode_nodes, encode, prepare_decoder, prepare_decoder_context, decode, decode_frames

.. autoclass:: DecoderContext

.. autoclass:: PartAutoencoder
   :show-inheritance:
   :members: specialize, extend

Part routing and detail features
--------------------------------

Compute geometry slots once from the reference mesh. Add the local routes
to each NumPy graph before converting its arrays to tensors. For a routed
decoder, preserve the order of group names when preparing new graphs.

.. autofunction:: geometry_slots

.. autofunction:: add_routes

.. autoclass:: SpatialDetail
   :show-inheritance:
   :members: routed_latents

Time integration
----------------

.. autoclass:: OneStepPredictor
   :show-inheritance:
   :members: forward_known

.. autoclass:: TemporalPredictor
   :show-inheritance:
   :members: forward_known

.. autoclass:: SelectiveStateSpaceBlock
   :show-inheritance:
   :members: bind_scan_kernel

.. autofunction:: affine_scan

Optional correction in physical units
-------------------------------------

Convert decoded displacement, reference positions and clearances to
millimetres before applying this stage. Contact indices refer to rows
of the decoded field. The static candidate pairs and normals approximate
contact at the selected nodes. They do not model sliding surface contact.

.. autoclass:: DynamicsCorrectionNetwork
   :show-inheritance:

.. autofunction:: contact_gap_mm
