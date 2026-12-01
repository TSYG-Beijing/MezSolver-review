# Fixed front barrier contact candidates

From this directory, run the following command to rebuild the catalog from the
packaged reference mesh. The generator requires NumPy.

```bash
python build_barrier_contacts.py --mesh assets/mesh_5663.npz \
    --front-x-mm 50 --face-tolerance-mm 0.1 --max-gap-mm 75 \
    --output assets/barrier_contacts.npz
python -m pytest -q test_build_barrier_contacts.py
```

The generator selects fixed-wall shell triangles whose three vertices satisfy
`abs(x - 50 mm) < 0.1 mm`. On the vehicle it considers the distinct node rows
of triangles having three non-wall vertices. Projection along the X axis must
land inside a selected wall triangle, including its boundary. Among the vertices
of covering triangles, it takes the closest in the YZ plane whose initial
signed gap lies within 0–75 mm. A tie resolves to the smaller global node row.
Geometry and reference shell connectivity are the only inputs to this search.

| Result on the packaged vehicle mesh | Value |
| --- | ---: |
| Fixed front wall triangles / unique vertices | 94 / 66 |
| Vehicle shell nodes in the reference slab / matched nodes | 4,690 / 4,690 |
| Vehicle regions containing matched nodes | 27 |
| Distinct wall vertices used as fixed masters | 10 |
| Initial signed gap, min / median / max | 10.753 / 42.005 / 74.989 mm |

The NPZ format is `oriented_node_contacts_v1`. Each row of `pairs` holds the
zero-based global mesh rows `[fixed wall master, vehicle slave]`.
`normals` points toward the vehicle along negative X. `fixed_master` is true
and `clearance_mm` is zero for every row. With the vehicle displacement
`u_slave`, the oriented gap in millimeters is
`dot(x_slave + u_slave - x_master, normal)`. Negative gap describes a predicted
crossing of the stationary reference plane. Positive gap permits free
separation, including the initial standoff.

This catalog represents one fixed, planar front face. It approximates shell
surfaces by nodal reference positions with zero thickness. The selected pairs
remain fixed as the vehicle moves. They can omit later contact by nodes
initially more than 75 mm away and can remain active geometrically after sliding
beyond the finite wall footprint. Moving barriers, other barriers, vehicle
self-contact, friction and element deletion require additional contact data or
handling. The catalog identifies potential wall penetration and supplies neither
active-contact history nor force labels.

The complete mesh SHA-256 stored in the catalog is
`b886dd2bae7d12fbfdebd09348c590127c0d85c0e1486fbb5df39f765ed4ccdb`.
Independent regeneration on this mesh produced an identical 10,327-byte file
with SHA-256 `4e8bc9b98799d2c45ccc40054a3241c4254feb311f9efa6f7cba69baad19c0b3`.
