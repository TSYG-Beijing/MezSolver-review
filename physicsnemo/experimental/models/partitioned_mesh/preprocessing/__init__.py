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

"""Finite-element preprocessing for static partitioned mesh graphs."""

from .adaptive import AdaptiveConfig, adaptive_partition, nodal_stretch
from .connectivity import edge_csr
from .element_labels import assign_element_regions
from .faces import build_face_adjacency
from .io import MeshTopology, load_mesh_topology
from .partition import MeshPartition, partition_mesh
from .partition_features import rebuild_partition_features
from .topology import TopologyConfig, TopologyGroup, build_mesh_topology

__all__ = [
    "AdaptiveConfig",
    "MeshPartition",
    "MeshTopology",
    "TopologyConfig",
    "TopologyGroup",
    "adaptive_partition",
    "assign_element_regions",
    "build_face_adjacency",
    "build_mesh_topology",
    "edge_csr",
    "load_mesh_topology",
    "nodal_stretch",
    "partition_mesh",
    "rebuild_partition_features",
]
