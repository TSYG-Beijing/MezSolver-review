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

"""Plot the Yaris training partition from the reference shell triangulation.

Run with --partition pointing to the vehicle_partition directory. The only
inputs are the public mesh, region labels, wheel groups and partition metadata.
The images illustrate shell ownership. Counts labelled as nodes include
solid and beam nodes as well. No simulation result or checkpoint is used.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import vtkmodules.vtkRenderingOpenGL2  # noqa: F401
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi
from vtkmodules.util.numpy_support import numpy_to_vtk, vtk_to_numpy
from vtkmodules.vtkCommonCore import vtkPoints
from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData
from vtkmodules.vtkRenderingCore import (
    vtkActor,
    vtkPolyDataMapper,
    vtkRenderer,
    vtkRenderWindow,
    vtkWindowToImageFilter,
)


def colors(codes):
    """Read hexadecimal sRGB colors."""
    return np.array(
        [list(bytes.fromhex(code)) for code in codes.split()], dtype=np.uint8
    )


PALETTE = colors(
    "56B6D7 F1A65B 70C6AA 8C98D9 EF7970 44A4A5 F5CB61 638BC6 "
    "A5CA76 BD92D0 68CCD0 E9889D 4599CD E7B490 97A9C7 6FAF8D"
)
RINGS = colors("5364AD 51A3D7 41BCA7 EFC856 F19047 CF5360")
INK, TEAL, GREY = "#122C43", "#006B73", "#435F74"


def read_inputs(directory):
    """Resolve solver shell labels through the original element indices."""
    assets = directory / "assets"
    meta = json.loads((directory / "manifest.json").read_text(encoding="utf8"))[
        "partition"
    ]
    with (
        np.load(assets / "mesh_5055.npz") as mesh,
        np.load(assets / "solver_region_labels.npz") as labels,
    ):
        xyz, faces = mesh["xyz"], mesh["triangles"]
        wall, owners = mesh["wall"], mesh["node_patch"]
        ids = labels["shell_region"][mesh["tri_element"]]
        if not np.array_equal(ids < 0, wall[faces].all(axis=1)):
            raise ValueError("Wall mask differs from element labels")
        if not np.array_equal(labels["node_region"], np.where(wall, -1, owners)):
            raise ValueError("Nodal ownership differs from solver labels")
    cabin = json.loads((assets / "whole_cabin_parts.json").read_text(encoding="utf8"))[
        "parts"
    ]
    wheel = "front_left"
    with np.load(assets / "wheel_training_groups.npz") as groups:
        rows = groups[wheel + "_rows"]
    rings = meta["ring_ids_by_wheel"][wheel]
    if not np.array_equal(np.sort(rings), np.unique(owners[rows])):
        raise ValueError("Wheel ring membership differs from the manifest")
    counts = np.array([np.count_nonzero(owners[rows] == region) for region in rings])
    keep = ids >= 0
    return xyz, faces[keep], ids[keep], meta, cabin, counts


def visibility(xyz, faces, eye, width):
    """Rasterize exact triangle IDs and orthographic depth with the same camera."""
    points = vtkPoints()
    points.SetData(numpy_to_vtk(xyz, deep=True))
    cells = vtkCellArray()
    cells.SetData(3, numpy_to_vtk(faces.ravel(), deep=True))
    poly = vtkPolyData()
    poly.SetPoints(points)
    poly.SetPolys(cells)
    codes = np.arange(1, len(faces) + 1, dtype=np.uint32)
    if len(codes) >= 2**24:
        raise ValueError("Face IDs exceed the capacity of RGB encoding")
    rgb = ((codes[:, None] >> np.array([0, 8, 16], np.uint32)) & 255).astype(np.uint8)
    poly.GetCellData().SetScalars(numpy_to_vtk(rgb, deep=True))
    mapper = vtkPolyDataMapper()
    mapper.SetInputData(poly)
    mapper.SetScalarModeToUseCellData()
    mapper.SetColorModeToDirectScalars()
    actor = vtkActor()
    actor.SetMapper(mapper)
    actor.GetProperty().LightingOff()
    ren = vtkRenderer()
    ren.SetBackground(0, 0, 0)
    ren.AddActor(actor)
    window = vtkRenderWindow()
    window.SetOffScreenRendering(True)
    window.SetMultiSamples(0)
    window.AddRenderer(ren)
    eye = np.array(eye, float)
    eye /= np.linalg.norm(eye)
    right = np.cross([0.0, 0.0, 1.0], eye)
    right /= np.linalg.norm(right)
    up = np.cross(eye, right)
    basis = np.array([right, up, eye])
    projected = xyz[np.unique(faces)] @ basis.T
    lo, hi = projected.min(axis=0), projected.max(axis=0)
    center = ((lo + hi) / 2) @ basis
    span = hi - lo
    pitch = span[0] / (width - 16)
    height = int(np.ceil(span[1] / pitch)) + 16
    window.SetSize(width, height)
    camera = ren.GetActiveCamera()
    camera.ParallelProjectionOn()
    camera.SetPosition(*(center + eye * 10000))
    camera.SetFocalPoint(*center)
    camera.SetViewUp(*up)
    camera.SetParallelScale(pitch * height / 2)
    camera.SetClippingRange(6000, 14000)
    window.Render()

    def raster(depth):
        """Read a top-to-bottom image of the current render buffer."""
        reader = vtkWindowToImageFilter()
        reader.SetInput(window)
        reader.ReadFrontBufferOff()
        if depth:
            reader.SetInputBufferTypeToZBuffer()
        else:
            reader.SetInputBufferTypeToRGB()
        reader.Update()
        data = vtk_to_numpy(reader.GetOutput().GetPointData().GetScalars())
        return data.reshape(height, width, -1)[::-1].copy()

    image = raster(False).astype(np.int32)
    decoded = image[:, :, 0] + (image[:, :, 1] << 8) + (image[:, :, 2] << 16)
    depth = (1 - raster(True)[:, :, 0]) * (8000 / pitch)
    window.Finalize()
    if decoded.max() > len(faces) or not decoded.any():
        raise RuntimeError("Offscreen renderer did not preserve triangle IDs")
    return decoded, depth


def contrast(ids, count, meta):
    """Choose distinct categorical colors for adjacent visible regions."""
    a = ids[:, 1:]
    b = ids[:, :-1]
    change = (a != b) & (a >= 0) & (b >= 0)
    pairs = np.unique(a[change] * count + b[change])
    neighbors = [set() for _ in range(count)]
    for pair in pairs:
        u, v = divmod(int(pair), count)
        neighbors[u].add(v)
        neighbors[v].add(u)
    choice = np.full(count, -1)
    rng = np.random.default_rng(5055)
    for i in sorted(range(count), key=lambda k: -len(neighbors[k])):
        used = [choice[j] for j in neighbors[i] if choice[j] >= 0]
        if used:
            distance = PALETTE[:, None].astype(float) - PALETTE[used]
            score = np.linalg.norm(distance, axis=2).min(axis=1)
            choice[i] = rng.choice(np.flatnonzero(score >= 0.78 * score.max()))
        else:
            choice[i] = rng.integers(len(PALETTE))
    lookup = PALETTE[choice]
    for rings in meta["ring_ids_by_wheel"].values():
        lookup[rings] = RINGS
    return lookup


def render(xyz, faces, owners, meta, eye, width):
    """Shade the visible shell surface and draw region and triangulation boundaries."""
    face, z = visibility(xyz, faces, eye, width)
    ids = np.r_[-1, owners][face]
    lookup = contrast(ids, meta["physical_regions"], meta)
    dx, dy = np.gradient(z)
    normal = (0.85 + 0.46 * dx + 0.27 * dy) / np.sqrt(1 + dx**2 + dy**2)
    light = 0.74 + 0.34 * np.clip(normal, -0.55, 1)
    for r in (3, 12, 37):
        for axis in (0, 1):
            for shift in (-r, r):
                dz = (np.roll(z, shift, axis=axis) - z) / r
                light -= 0.046 * np.clip((dz - 0.8) / 4, 0, 1)
    border = np.zeros(z.shape, dtype=bool)
    wire = np.zeros(z.shape, dtype=bool)
    for axis in (0, 1):
        border |= (ids != np.roll(ids, 1, axis=axis)) | (
            np.abs(np.roll(z, 1, axis=axis) - z) > 20
        )
        wire |= face != np.roll(face, 1, axis=axis)
    light[wire] *= 0.92
    edge = ndi.gaussian_filter(border.astype(np.float32), 0.75)
    light *= 1 - np.minimum(0.55, edge * 0.95)
    rgb = np.clip(lookup[ids] * light[:, :, None], 0, 255).astype(np.uint8)
    rgb[face == 0] = 255
    return Image.fromarray(rgb)


def label(draw, x, y, text, size, fill=INK, bold=False, anchor="lm"):
    """Draw text using a font shipped with Matplotlib."""
    spec = font_manager.FontProperties(
        family="DejaVu Sans", weight="bold" if bold else "normal"
    )
    font = ImageFont.truetype(font_manager.findfont(spec), size)
    draw.text((x, y), text, font=font, fill=fill, anchor=anchor)


def canvas(title, note, tag, height):
    """Use a consistent header across figures."""
    image = Image.new("RGB", (3200, height), "white")
    draw = ImageDraw.Draw(image)
    label(draw, 94, 99, title, 86, bold=True)
    label(draw, 3106, 100, tag, 53, TEAL, True, "rm")
    label(draw, 98, 202, note, 46, GREY)
    draw.line((96, 271, 3104, 271), fill="#B8CDD9", width=4)
    return image, draw


def place(image, view, x, y, width, height):
    """Fit the orthographic projection in its panel without stretching it."""
    view.thumbnail((width, height), Image.Resampling.LANCZOS)
    image.paste(view, (x + (width - view.width) // 2, y + (height - view.height) // 2))


def overview(xyz, faces, ids, meta, destination):
    """Render the full car with the rigid barrier removed."""
    total = meta["node_training_regions"]
    physical = meta["physical_regions"]
    barrier = meta["auxiliary_wall_groups"]
    image, draw = canvas(
        "Full-vehicle mesh partition",
        f"{physical:,} vehicle regions   +   {barrier} barrier regions   =   {total:,} training regions",
        "Toyota Yaris   /   Reference mesh",
        2170,
    )
    view = render(xyz, faces, ids, meta, [0.86, 1.0, 0.5], 4400)
    place(image, view, 95, 324, 3010, 1640)
    draw.line((96, 2020, 3104, 2020), fill="#B8CDD9", width=4)
    label(
        draw,
        96,
        2090,
        "Shell surfaces only. Colors distinguish regions and may repeat.",
        45,
        GREY,
    )
    label(draw, 3104, 2090, "Barrier hidden", 46, TEAL, True, "rm")
    # Downsample once for the inline view in the guide.
    image.thumbnail((2944, 2000), Image.Resampling.LANCZOS)
    image.save(destination / "partition-overview.png", optimize=True)


def details(xyz, faces, ids, meta, cabin, counts, destination):
    """Compare whole cabin parts with radial wheel bands."""
    rings = meta["ring_ids_by_wheel"]["front_left"]
    groups = Counter(part["group"] for part in cabin)
    cabin_mask = np.isin(ids, [part["region_id"] for part in cabin])
    wheel_mask = np.isin(ids, rings)
    image, draw = canvas(
        "Cabin and wheel partitions",
        "Cabin regions follow individual parts. Each wheel is divided into concentric bands.",
        "Toyota Yaris   /   Local views",
        1880,
    )
    label(draw, 96, 370, "A    Cabin parts", 65, TEAL, True)
    label(draw, 1870, 370, "B    Front left wheel", 65, TEAL, True)
    draw.line((1775, 343, 1775, 1800), fill="#D3E0E7", width=4)
    view = render(xyz, faces[cabin_mask], ids[cabin_mask], meta, [0.65, 1, 0.75], 2800)
    place(image, view, 83, 480, 1605, 1070)
    view = render(xyz, faces[wheel_mask], ids[wheel_mask], meta, [0, 1, 0], 1850)
    place(image, view, 1860, 462, 1240, 1020)
    label(draw, 96, 1644, f"{len(cabin)} part regions", 54, bold=True)
    label(
        draw,
        96,
        1742,
        "    /    ".join(
            f"{k.title()}  {groups[k]}" for k in ("seats", "controls", "trim", "floor")
        ),
        44,
        GREY,
    )
    label(draw, 1870, 1585, f"{counts.sum():,} nodes", 49, bold=True)
    label(draw, 3104, 1585, "Hub to tread", 44, GREY, anchor="rm")
    for i, (color, count) in enumerate(zip(RINGS, counts, strict=True)):
        x = 1870 + i * 208
        draw.rectangle((x, 1653, x + 192, 1683), fill=tuple(color))
        label(draw, x + 96, 1744, f"{count:,}", 44, INK, True, "mm")
    image.save(destination / "partition-details.png")


def main():
    """Generate both images using the partition supplied on the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partition", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    xyz, faces, ids, meta, cabin, counts = read_inputs(args.partition)
    overview(xyz, faces, ids, meta, args.output)
    details(xyz, faces, ids, meta, cabin, counts, args.output)


if __name__ == "__main__":
    main()
