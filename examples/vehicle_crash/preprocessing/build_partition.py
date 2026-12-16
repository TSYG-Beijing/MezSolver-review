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

"""Rebuild the reference vehicle partition from a verified parent or adjusted labels."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np

from physicsnemo.experimental.models.MezSolver.preprocessing import (
    assign_element_regions,
    partition_mesh,
)
from physicsnemo.experimental.models.MezSolver.preprocessing.io import (
    array_sha256,
    file_sha256,
)

PARTITION = Path(__file__).resolve().parents[1] / "vehicle_partition"


def _read(path):
    """Read a UTF-8 JSON manifest."""
    return json.loads(path.read_bytes())


def _verify_source(path, expected):
    """Reject a different mesh revision before reading any ownership arrays."""
    if file_sha256(path) != expected:
        raise ValueError(f"Unexpected SHA-256 for {path.name}")


def _physical_labels(mesh, regularized):
    """Read the engineering-adjusted physical labels in solver node order."""
    if regularized is None:
        labels = np.where(mesh["wall"], -1, mesh["node_patch"])
    else:
        with np.load(regularized, allow_pickle=False) as partition:
            if not np.array_equal(partition["node_ids"], mesh["node_ids"]):
                raise ValueError("Adjusted labels use a different solver node order")
            labels = partition["node_region"]
    if not np.array_equal(labels < 0, mesh["wall"]):
        raise ValueError("Physical partition and barrier mask disagree")
    return labels


def _merge(mesh, labels, part_table, selected, rings):
    """Derive whole-part membership from node topology owners and PIDs."""
    primary = None
    if selected:
        owner = mesh["owner_region"]
        lookup = np.asarray(part_table)
        primary = np.where(owner >= 0, lookup[owner], -1)
    src = np.repeat(np.arange(len(labels), dtype=np.int32), np.diff(mesh["edge_ptr"]))
    dst = mesh["neighbors"]
    half = src < dst
    edges = np.column_stack((src[half], dst[half]))
    result = partition_mesh(
        labels,
        edges,
        part_ids=primary,
        whole_parts=selected,
        reserved_regions=rings,
        auxiliary_groups=mesh["node_patch"],
    )
    if not np.array_equal(result.parent_ids, np.arange(len(result.parent_ids))):
        raise ValueError("The reference vehicle requires compact physical source IDs")
    return result


def _solver_labels(path, mesh, source_labels, result):
    """Vote on the parent graph before merging and overriding complete parts."""
    import h5py

    arrays = {"node_region": result.node_region}
    with h5py.File(path, "r") as data:
        if not np.array_equal(data["nodes/ids"][:], mesh["node_ids"]):
            raise ValueError("Element file uses a different solver node order")
        for name in ("shell", "solid", "beam"):
            group = data[f"elements/{name}"]
            arrays[name + "_region"] = assign_element_regions(
                group["node_indexes"][:],
                source_labels,
                region_map=result.old_to_new,
                part_ids=group["part_ids"][:],
                part_regions=result.part_regions,
            )
    return arrays


def _feature_fields(path, mesh, result):
    """Read only undeformed shell and solid surface areas and coherence settings."""
    import h5py

    from physicsnemo.experimental.models.MezSolver.preprocessing import (
        rebuild_partition_features,
    )

    with h5py.File(path, "r") as h:
        if not np.array_equal(h["node_ids"][:], mesh["node_ids"]) or not np.array_equal(
            h["node_owner_region"][:], mesh["owner_region"]
        ):
            raise ValueError("Normal file and mesh disagree on solver rows or owners")
        areas = []
        for name in ("shell", "solid"):
            node = h[name + "/node_region"]
            areas.append(
                np.bincount(
                    node["node_index"][:],
                    weights=node["area"][:],
                    minlength=len(result.node_patch),
                )
            )
        coherence = float(h.attrs["direction_min_coherence"])
    return rebuild_partition_features(
        mesh,
        result.node_patch,
        result.core_ptr,
        result.core_indices,
        normal_areas=np.column_stack(areas),
        min_coherence=coherence,
    )


def _save_mesh(path, mesh, result, normals):
    """Replace membership and feature fields while preserving archive order."""
    updated = _feature_fields(normals, mesh, result)
    updated.update(result.mesh_fields())
    np.savez_compressed(
        path, **{k: updated[k] if k in updated else mesh[k] for k in mesh}
    )


def _save(destination, mesh, labels, result, *, elements, normals, mesh_name):
    """Write only derived arrays and preserve the original solver row ordering."""
    np.save(
        destination / "old_to_new_training_region.npy",
        result.old_to_new,
        allow_pickle=False,
    )
    np.save(
        destination / "training_region_ids.npy",
        result.training_region_ids,
        allow_pickle=False,
    )
    np.savez_compressed(
        destination / "parent_core_overlaps.npz",
        old_core=np.arange(len(result.old_to_new), dtype=np.int32),
        new_core=result.old_to_new,
        node_count=result.parent_sizes,
    )
    if elements is not None:
        np.savez_compressed(
            destination / "solver_region_labels.npz",
            **_solver_labels(elements, mesh, labels, result),
        )
    if normals is None:
        np.savez_compressed(
            destination / "partition.npz",
            **result.mesh_fields(),
            node_region=result.node_region,
        )
    else:
        _save_mesh(destination / mesh_name, mesh, result, normals)


def _compare(directory, assets, mesh_name, strict):
    """Read reference arrays only after independent reconstruction has finished."""
    for path in sorted(directory.iterdir()):
        if path.name == "old_to_new_training_region.npy":
            with np.load(
                assets / "parent_core_overlaps.npz", allow_pickle=False
            ) as prior:
                np.testing.assert_array_equal(
                    np.load(path, allow_pickle=False), prior["new_core"], strict=True
                )
            continue
        if path.name == "partition.npz":
            with (
                np.load(path, allow_pickle=False) as ours,
                np.load(assets / mesh_name, allow_pickle=False) as existing,
                np.load(
                    assets / "solver_region_labels.npz", allow_pickle=False
                ) as labels,
            ):
                for k in ours.files:
                    ref = labels if k == "node_region" else existing
                    np.testing.assert_array_equal(
                        ours[k], ref[k], strict=True, err_msg=k
                    )
            print("Verified the core layout, graph and physical node labels")
            continue
        target = assets / path.name
        if path.suffix == ".npy":
            np.testing.assert_array_equal(
                np.load(path, allow_pickle=False),
                np.load(target, allow_pickle=False),
                strict=True,
            )
        else:
            with (
                np.load(path, allow_pickle=False) as ours,
                np.load(target, allow_pickle=False) as existing,
            ):
                if ours.files != existing.files:
                    raise ValueError(f"Array order differs for {path.name}")
                for k in ours.files:
                    np.testing.assert_array_equal(
                        ours[k], existing[k], strict=True, err_msg=k
                    )
        identical = file_sha256(target) == file_sha256(path)
        if strict and not identical:
            raise ValueError(f"Arrays match but archive bytes differ for {path.name}")
        print(f"{path.name} arrays match, identical file bytes: {identical}")


def rebuild(
    root,
    source,
    output,
    *,
    regularized=None,
    elements=None,
    normals=None,
    compare=False,
    strict_bytes=False,
    parent_only=False,
):
    """Regenerate the vehicle partition without using the published membership map."""
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Choose a new output directory: {output}")
    if parent_only and (regularized is None or normals is None or elements is not None):
        raise ValueError(
            "Parent replay requires --regularized and --normals without --elements"
        )
    if regularized is not None and normals is not None and not parent_only:
        raise ValueError(
            "Use --parent-only first, then rebuild the final features from the verified parent"
        )
    manifest = _read(root / "manifest.json")
    info = manifest["partition"]
    if regularized is None:
        _verify_source(source, info["parent_mesh_sha256"])
    else:
        source_info = _read(root / "candidate_config.json")
        _verify_source(source, source_info["base_mesh_sha256"])
        _verify_source(regularized, source_info["regularized_sha256"])
    mesh_name = Path(manifest["mesh_cache"]).name
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        with np.load(source, allow_pickle=False) as mesh:
            labels = _physical_labels(mesh, regularized)
            if parent_only:
                parent = _merge(mesh, labels, None, [], [])
                path = stage / "parent_mesh.npz"
                _save_mesh(path, mesh, parent, normals)
                _verify_source(path, info["parent_mesh_sha256"])
                stage.rename(output)
                print(f"Verified the parent archive in {output}")
                return parent
            parts = _read(root / info["whole_parts"])["parts"]
            # Only the ordered list of PIDs is a design input. No saved region IDs,
            # parent memberships, node counts or target label arrays enter the merge.
            selected = [part["pid"] for part in parts]
            rings = [
                r for group in info["parent_ring_ids_by_wheel"].values() for r in group
            ]
            lookup = _read(root / manifest["material_weights"])["region_part_id"]
            result = _merge(mesh, labels, lookup, selected, rings)
            for field, array in (
                ("solver_node_ids", mesh["node_ids"]),
                ("node_patch", result.node_patch),
                ("physical_node_region", result.node_region),
            ):
                if (
                    array_sha256(array.astype("<i4", copy=False))
                    != info[field + "_int32_sha256"]
                ):
                    raise ValueError(f"Unexpected {field} assignment")
            _save(
                stage,
                mesh,
                labels,
                result,
                elements=elements,
                normals=normals,
                mesh_name=mesh_name,
            )
        if strict_bytes:
            # Check the committed digest before reading the local comparison
            # archive. Matching two stale files is insufficient.
            if normals is not None:
                _verify_source(stage / mesh_name, manifest["mesh_sha256"])
            _verify_source(
                stage / "old_to_new_training_region.npy",
                _read(root / "candidate_config.json")["map_sha256"],
            )
        if compare or strict_bytes:
            _compare(stage, root / "assets", mesh_name, strict_bytes)
        stage.rename(output)
    print(
        f"Rebuilt {len(result.node_patch):,} nodes in {len(result.training_region_ids):,} training regions"
    )
    return result


def main():
    """Parse reference inputs and optional solver and geometry data."""
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--partition", type=Path, default=PARTITION, help="Vehicle metadata directory"
    )
    cli.add_argument(
        "--mesh",
        type=Path,
        required=True,
        help="Verified parent mesh, or the original base mesh with --regularized",
    )
    cli.add_argument(
        "--regularized",
        type=Path,
        help="Archived engineering-adjusted regularized.npz (SHA-256 checked)",
    )
    cli.add_argument(
        "--elements", type=Path, help="Solver shared_mesh.h5 for element labels"
    )
    cli.add_argument(
        "--normals",
        type=Path,
        help="Reference normals HDF5 for the complete training mesh",
    )
    cli.add_argument(
        "--parent-only",
        action="store_true",
        help="Reconstruct and verify the complete intermediate parent archive",
    )
    cli.add_argument(
        "--compare",
        action="store_true",
        help="Check field order, shapes, dtypes and values against local assets",
    )
    cli.add_argument(
        "--strict-bytes",
        action="store_true",
        help="Also require identical compressed reference files",
    )
    cli.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New directory for reconstructed files",
    )
    args = cli.parse_args()
    rebuild(
        args.partition,
        args.mesh,
        args.output,
        regularized=args.regularized,
        elements=args.elements,
        normals=args.normals,
        compare=args.compare,
        strict_bytes=args.strict_bytes,
        parent_only=args.parent_only,
    )


if __name__ == "__main__":
    main()
