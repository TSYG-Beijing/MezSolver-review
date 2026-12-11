# SPDX-License-Identifier: Apache-2.0
import numpy as np
import torch

from displacement.spatial_detail import SpatialDetail, geometry_slots


def test_quartile_sign_ties_and_small_patch():
    x = np.repeat(np.arange(6), 2)
    mesh = dict(
        core_ptr=np.array([0, 8, 12]),
        core_indices=np.arange(12),
        xyz=np.column_stack((x * 0, x, x * 0)),
    )
    large, code = geometry_slots(mesh, threshold=8)
    np.testing.assert_array_equal(large, [True, False])
    np.testing.assert_array_equal(code, [0, 0, 1, 1, 2, 2, 3, 3, 0, 0, 0, 0])
    mesh["core_indices"][:8] = np.arange(7, -1, -1)
    np.testing.assert_array_equal(code, geometry_slots(mesh, threshold=8)[1])


def test_detail_mask_routing_and_gradient():
    module = SpatialDetail(8)
    batch = dict(
        core_index=torch.arange(9),
        core_patch=torch.tensor([0] * 8 + [1]),
        large_patch=torch.tensor([True, False]),
        core_slot=torch.arange(9) // 2 % 4,
        observed=torch.ones(9, 3),
        q=torch.randn(9, 3),
        detail_ids=torch.tensor([0, 1, 2, 3, 4]),
    )
    batch["observed"][6:8] = 0
    features = torch.randn(10, 8, requires_grad=True)
    z = module(features, batch)
    assert z[0, 96:].count_nonzero() == 0 and z[1].count_nonzero() == 0
    assert z[0, :96].count_nonzero() > 0
    base = torch.randn(2, 128)
    combined = torch.cat((base, z), -1)[None]
    out = module.routed_latents(combined, batch)
    torch.testing.assert_close(out[0], base[[0, 0, 0, 0, 1]])
    out[0, 0].sum().backward(retain_graph=True)
    assert module.fuse.weight.grad.norm() > 0
    with torch.no_grad():
        module.fuse.weight.fill_(0.02)
    out = module.routed_latents(combined, batch)
    out[0, 0].sum().backward()
    assert features.grad[:6].norm() > 0
    assert features.grad[6:].count_nonzero() == 0
    torch.testing.assert_close(out[0, -1], base[1])
