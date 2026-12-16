# SPDX-FileCopyrightText: Copyright (c) 2023 - 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Build label-free correction graphs from verified shell edges and oriented contact pairs."""

import numpy as np
import torch

from physicsnemo.experimental.models.MezSolver.model import contact_gap_mm

from ..preprocessing.circular_assemblies import CircularAssemblyGroups
from ..preprocessing.graph import csr_take
from ..preprocessing.io import file_sha256 as file_hash
from ..preprocessing.io import resolve_path
from ..preprocessing.seams import SeamEdges

CONTACT_FORMAT = "oriented_node_contacts_v1"


def _asset(data, name, override=None):
    """Resolve a topology asset and verify its checksum when supplied by the manifest."""
    declared = data.manifest.get(name)
    path = override if override is not None else declared
    if path is None:
        return None
    resolved = resolve_path(path, data.path.parent)
    if declared and resolved == resolve_path(declared, data.path.parent):
        expected = data.manifest.get(name + "_sha256")
        if expected and file_hash(resolved) != expected:
            raise ValueError(f"Invalid checksum for {name}")
    return resolved


def _index(owners, size):
    """Group source rows by owner so graph binding touches only selected patches."""
    order = np.argsort(owners, kind="stable")
    ptr = np.r_[0, np.bincount(owners, minlength=size).cumsum()]
    return ptr, order


def _check_pairs(pairs, count, name):
    """Check integer node pairs for self-edges and out-of-range endpoints."""
    if pairs.ndim != 2 or pairs.shape[1] != 2 or pairs.dtype.kind not in "iu":
        raise ValueError(f"{name} must be an integer [count,2] array")
    if (
        np.any(pairs < 0)
        or np.any(pairs >= count)
        or np.any(pairs[:, 0] == pairs[:, 1])
    ):
        raise ValueError(f"Invalid endpoints in {name}")


class CorrectionTopology:
    """Undirected physical mesh edges, directed contact candidates and one-hop patch support."""

    def __init__(
        self,
        data,
        edges,
        edge_types,
        contact_pairs,
        normals,
        clearance_mm,
        fixed_master,
    ):
        """Validate physical edges and contact data, then index them by mesh patch."""
        self.mesh_sha = data.manifest["mesh_sha256"]
        self.node_patch = data.mesh["node_patch"]
        count = len(self.node_patch)
        _check_pairs(edges, count, "mesh edges")
        if np.any(edges[:, 0] >= edges[:, 1]) or len(np.unique(edges, axis=0)) != len(
            edges
        ):
            raise ValueError("Physical edges must be unique, ordered pairs")
        if (
            edge_types.shape != (len(edges),)
            or edge_types.dtype.kind not in "iu"
            or np.any((edge_types < 1) | (edge_types > 3))
        ):
            raise ValueError("Expected one assembly/seam bit mask per physical edge")
        _check_pairs(contact_pairs, count, "contact pairs")
        c = len(contact_pairs)
        if len(np.unique(np.sort(contact_pairs, axis=1), axis=0)) != c:
            raise ValueError("Duplicate or reversed contact candidate")
        if (
            normals.shape != (c, 3)
            or normals.dtype.kind != "f"
            or not np.allclose(np.linalg.norm(normals, axis=1), 1, atol=1e-4, rtol=0)
        ):
            raise ValueError("Each contact requires a finite unit normal")
        if (
            clearance_mm.shape != (c,)
            or clearance_mm.dtype.kind not in "fiu"
            or not np.all(np.isfinite(clearance_mm))
            or np.any(clearance_mm < 0)
        ):
            raise ValueError("Expected a finite nonnegative clearance per contact")
        if fixed_master.shape != (c,) or fixed_master.dtype != bool:
            raise ValueError("Expected one boolean fixed_master flag per contact")
        self.fixed_nodes = np.zeros(count, bool)
        self.fixed_nodes[contact_pairs[fixed_master, 0]] = True
        if np.any(self.fixed_nodes[contact_pairs[~fixed_master, 0]]) or np.any(
            self.fixed_nodes[contact_pairs[:, 1]]
        ):
            raise ValueError("A fixed master cannot also be a mobile contact endpoint")
        self.edges = edges.astype(np.int64, copy=False)
        self.edge_types = edge_types.astype(np.int64, copy=False)
        self.contact_pairs = contact_pairs.astype(np.int64, copy=False)
        self.normals = normals.astype(np.float32, copy=False)
        self.clearance_mm = clearance_mm.astype(np.float32, copy=False)
        self.fixed_master = fixed_master

        patches = data.patch_count
        m = self.node_patch[self.edges]
        cpatch = self.node_patch[self.contact_pairs]
        # To score a mobile contact master's corrected position we also need
        # the master's one-hop messages, even if only its slave was selected.
        mobile = np.unique(cpatch[~fixed_master, ::-1], axis=0)
        self._mobile_neighbors = mobile[:, 1]
        self._mobile_ptr, self._mobile_order = _index(mobile[:, 0], patches)
        pairs = np.unique(np.concatenate((m, m[:, ::-1], cpatch[:, ::-1])), axis=0)
        self._neighbors = pairs[:, 1]
        self._neighbor_ptr, self._neighbor_order = _index(pairs[:, 0], patches)
        self._mesh_index = _index(m[:, 0], patches)
        self._contact_index = _index(cpatch[:, 1], patches)
        self._slave_patches = np.unique(cpatch[:, 1])

    @classmethod
    def load(cls, path, data):
        """Load existing shell assets and optional contact NPZ, without opening trajectory labels."""
        assemblies = data.circular_assemblies
        if assemblies is None:
            assembly_path = _asset(data, "circular_assembly_groups") or _asset(
                data, "wheel_groups"
            )
            if assembly_path:
                assemblies = CircularAssemblyGroups.load(
                    assembly_path, data.mesh, data.manifest["mesh_sha256"]
                )
        seams = data.seams
        if seams is None:
            seam_path = _asset(data, "seam_edges")
            if seam_path:
                seams = SeamEdges(data, seam_path)
        pieces, types = [], []
        for group in (assemblies or {}).values():
            pieces.append(group.edges)
            types.append(1 + 2 * group.interface.astype(np.int64))
        if seams is not None:
            pieces.append(seams.edges)
            types.append(np.full(len(seams.edges), 2, np.int64))
        edges = np.empty((0, 2), np.int64)
        edge_types = np.empty(0, np.int64)
        if pieces:
            edges, inverse = np.unique(
                np.sort(np.concatenate(pieces), axis=1), axis=0, return_inverse=True
            )
            edge_types = np.zeros(len(edges), np.int64)
            np.bitwise_or.at(edge_types, inverse.reshape(-1), np.concatenate(types))
        contact_path = _asset(data, "contact_pairs", path)
        contacts = np.empty((0, 2), np.int64)
        normals = np.empty((0, 3), np.float32)
        clearance = np.empty(0, np.float32)
        fixed = np.empty(0, bool)
        if contact_path:
            with np.load(contact_path, allow_pickle=False) as asset:
                if (
                    str(asset["format"]) != CONTACT_FORMAT
                    or str(asset["mesh_sha256"]) != data.manifest["mesh_sha256"]
                ):
                    raise ValueError(
                        "Contact asset format or reference mesh identity mismatch"
                    )
                contacts, normals, clearance, fixed = (
                    asset[key]
                    for key in ("pairs", "normals", "clearance_mm", "fixed_master")
                )
        return cls(data, edges, edge_types, contacts, normals, clearance, fixed)

    def to_state(self):
        """Return only CPU tensors for weights-only loading of self-contained checkpoints."""
        state = {
            key: torch.from_numpy(getattr(self, key))
            for key in (
                "edges",
                "edge_types",
                "contact_pairs",
                "normals",
                "clearance_mm",
                "fixed_master",
            )
        }
        state["mesh_sha256"] = torch.tensor(
            list(bytes.fromhex(self.mesh_sha)), dtype=torch.uint8
        )
        state["version"] = torch.tensor(1)
        return state

    @classmethod
    def from_state(cls, state, data):
        """Reconstruct and validate a packaged topology against the inference mesh."""
        if (
            int(state["version"]) != 1
            or bytes(state["mesh_sha256"].cpu().tolist()).hex()
            != data.manifest["mesh_sha256"]
        ):
            raise ValueError("Correction topology version or mesh identity mismatch")
        return cls(
            data,
            *(
                state[k].detach().cpu().numpy()
                for k in (
                    "edges",
                    "edge_types",
                    "contact_pairs",
                    "normals",
                    "clearance_mm",
                    "fixed_master",
                )
            ),
        )

    def expand_patches(self, selected, data):
        """Return all patches needed for exact one-pass outputs and selected-slave gap scores."""
        selected = np.unique(np.asarray(selected, np.int64))
        _, mobile = csr_take(self._mobile_ptr, self._mobile_order, selected)
        support = np.union1d(selected, self._mobile_neighbors[mobile])
        _, neighbor = csr_take(self._neighbor_ptr, self._neighbor_order, support)
        return np.union1d(support, self._neighbors[neighbor])

    def sample_contact_patches(self, rng, available, budget):
        """Select a slave-bearing patch and fill the budget, or return None for an ineligible case."""
        available = np.unique(np.asarray(available, np.int64))
        eligible = np.intersect1d(available, self._slave_patches, assume_unique=True)
        if budget < 1:
            raise ValueError("Contact patch budget must be positive")
        if not len(eligible):
            return None
        first = int(rng.choice(eligible))
        rest = available[available != first]
        fill = rng.choice(rest, min(len(rest), budget - 1), replace=False)
        return np.sort(np.r_[first, fill])

    def bind(self, nodes):
        """Map both endpoints to decoded output rows without assuming output ordering."""
        n = np.asarray(nodes)
        order = np.argsort(n)
        sorted_nodes = n[order]
        if not len(n) or np.any(np.diff(sorted_nodes) <= 0):
            raise ValueError("Correction requires nonempty, unique decoded node rows")
        patches = np.unique(self.node_patch[n])

        def local(index, pairs):
            """Map pairs with both endpoints in the decoded set to local row indices."""
            _, ids = csr_take(*index, patches)
            pair = pairs[ids]
            pos = np.searchsorted(sorted_nodes, pair)
            keep = (pos < len(n)).all(1) & (
                sorted_nodes[pos.clip(max=len(n) - 1)] == pair
            ).all(1)
            return ids[keep], order[pos[keep]].T.copy()

        mesh_ids, mesh = local(self._mesh_index, self.edges)
        contact_ids, contacts = local(self._contact_index, self.contact_pairs)
        return mesh, self.edge_types[mesh_ids], contacts, contact_ids


def apply_dynamics_correction(
    network,
    data,
    graph,
    initial,
    prediction,
    topology,
    scoring_nodes=None,
    scoring_frames=None,
):
    """Correct normalized predictions and sum squared negative normal gaps in mm².

    Only initially observed endpoints and prescribed fixed masters can take
    part. Each active candidate is scored once per time point by slave-node
    ownership, including open candidates whose penalty is zero.
    """
    nodes = graph["output_nodes"]
    mesh, types, contacts, ids = topology.bind(nodes)
    device = prediction.device

    def tensor(values):
        """Copy topology arrays to the correction network device."""
        return torch.as_tensor(values, device=device)

    xyz = tensor(np.asarray(data.mesh["xyz"][nodes], np.float32))
    std, mean = tensor(data.std), tensor(data.mean)
    p = prediction.float()
    physical = p * std + mean
    pairs, normals = tensor(contacts), tensor(topology.normals[ids])
    clearance, fixed = (
        tensor(topology.clearance_mm[ids]),
        tensor(topology.fixed_master[ids]),
    )
    fixed_nodes = tensor(topology.fixed_nodes[nodes])
    observed = initial["observed"][initial["decode_index"]].bool().all(-1)
    corrected = network(
        physical,
        xyz,
        tensor(mesh),
        tensor(types),
        pairs,
        normals,
        clearance,
        fixed,
        observed,
        fixed_nodes,
    )
    # Add only the learned delta to avoid round-off in a zero-initialized model.
    normalized = p + (corrected - physical) / std
    master, slave = pairs.unbind(0)
    use = (observed[master] | fixed) & observed[slave]
    if scoring_nodes is not None:
        use = use & tensor(np.isin(nodes[contacts[1]], scoring_nodes))
    if scoring_frames is not None:
        corrected = corrected.index_select(
            0, torch.as_tensor(scoring_frames, device=device, dtype=torch.long)
        )
    known = torch.where((observed & ~fixed_nodes)[..., None], corrected, 0.0)
    gap = contact_gap_mm(known, xyz, pairs, normals, clearance, fixed)
    counted = use.expand_as(gap)
    square = torch.where(counted, (-gap).clamp_min(0), 0.0).square().sum()
    return normalized, {
        "penetration_squared_sum_mm2": square,
        "contact_count": counted.sum(),
    }
