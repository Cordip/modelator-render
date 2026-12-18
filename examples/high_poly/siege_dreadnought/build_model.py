"""Siege walker in mm. Blender 5.3.1 with bundled NumPy, no add-ons.

blender --background --factory-startup --python build_model.py
Append -- --ultra or set ULTRA_20M=1 for the binary benchmark.
Run render.py with modelator_render to inspect either export.
"""

from contextlib import contextmanager
from math import atan2, ceil, cos, degrees, floor, hypot, pi, radians, sin, sqrt, tau
import json
import os
from pathlib import Path
import sys
import time
from zipfile import ZipFile, ZIP_DEFLATED

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector
import numpy as np

HERE = Path(__file__).resolve().parent
ULTRA = os.environ.get("ULTRA_20M") == "1" or (
    "--" in sys.argv and "--ultra" in sys.argv[sys.argv.index("--") + 1 :]
)
transform = Matrix.Identity(4)
groups = {}


def part(name):
    global pieces
    pieces = groups[name] = []


@contextmanager
def frame(center, rot=(0, 0, 0)):
    global transform
    old = transform
    m = rot if isinstance(rot, Matrix) else Euler(tuple(map(radians, rot))).to_matrix()
    transform = old @ Matrix.Translation(center) @ m.to_4x4()
    try:
        yield
    finally:
        transform = old


def axial(a, z):
    return frame(a, (Vector(z) - Vector(a)).to_track_quat("Z", "Y").to_matrix())


def raw(verts, faces, b=0):
    """Build and finish the skin locally before fitting it into the assembly."""
    mesh = bpy.data.meshes.new("Casting")
    mesh.from_pydata(verts, [], faces)
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bm.transform(transform)
    bm.normal_update()
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    if b:
        edges = [e for e in bm.edges if e.calc_face_angle(0) > 0.53]
        bmesh.ops.bevel(
            bm, geom=edges, offset=b, segments=4 if ULTRA else 2, profile=0.5, clamp_overlap=True, affect="EDGES"
        )
    bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 3])
    bm.to_mesh(mesh)
    bm.free()
    pieces.append(mesh)


def bridge(a, z):
    if len(a) == 1:
        return [(a[0], z[j - 1], v) for j, v in enumerate(z)]
    if len(z) == 1:
        return [(a[j - 1], z[0], v) for j, v in enumerate(a)]
    return [(a[j - 1], z[j - 1], v, a[j]) for j, v in enumerate(z)]


def loft(rows, b=0):
    n = len(rows[0])
    faces = [list(range(n)), list(range((len(rows) - 1) * n, len(rows) * n))]
    for j in range(0, (len(rows) - 1) * n, n):
        faces.extend(bridge(range(j, j + n), range(j + n, j + 2 * n)))
    raw([v for row in rows for v in row], faces, b)


def prism(points, lo, hi, axis="y", b=0.35):
    i = "xyz".index(axis)
    loft([[(*p[:i], h, *p[i:]) for p in points] for h in (lo, hi)], b)


def box(center, size, b=0.4, rot=(0, 0, 0)):
    x, y, z = (v / 2 for v in size)
    with frame(center, rot):
        prism([(-x, -y), (x, -y), (x, y), (-x, y)], -z, z, "z", b)


def turn(a, z, profile, n=24):
    verts, rows, faces = [], [], []
    if ULTRA and n >= 12:
        n *= 2
    circle = [(cos(t * tau / n), sin(t * tau / n)) for t in range(n)]
    for h, r in profile:
        i = len(verts)
        if r:
            verts.extend((x * r, y * r, h) for x, y in circle)
        else:
            verts.append((0, 0, h))
        rows.append(range(i, len(verts)))
    for i, row in enumerate(rows):
        if len(row) + len(rows[i - 1]) > 2:
            faces.extend(bridge(rows[i - 1], row))
    with axial(a, z):
        raw(verts, faces)


def cyl(a, z, r, b=0.18, n=20):
    h = (Vector(a) - Vector(z)).length
    b = min(b, r * 0.42, h * 0.43)
    p = [(0, r - b), (b, r), (h - b, r), (h, r - b)] if b else [(0, r), (h, r)]
    turn(a, z, [(0, 0), *p, (h, 0)], n)


def ring(a, z, r, ri, b=0.14, n=24):
    h = (Vector(a) - Vector(z)).length
    b = min(b, (r - ri) * 0.42, h * 0.43)
    turn(
        a,
        z,
        [(0, ri + b), (0, r - b), (b, r), (h - b, r), (h, r - b), (h, ri + b), (h - b, ri), (b, ri)]
        if b
        else [(0, ri), (0, r), (h, r), (h, ri)],
        n,
    )


def bolt(p, d, r=0.62):
    # Countersunk hexagonal socket surrounded by a chamfered round flange.
    with axial(p, Vector(p) + Vector(d)):
        rows = []
        n = 24 if ULTRA else 12
        profile = [(-0.68, 0.78), (-0.06, 1), (0.26, 1), (0.52, 0.81), (0.52, 0.47), (0.39, 0.36), (0.06, 0.36)]
        if ULTRA:
            profile = [
                (-0.68, 0.78),
                (-0.10, 0.96),
                (0.02, 1.04),
                (0.13, 1.04),
                (0.19, 0.95),
                (0.19, 0.88),
                (0.31, 0.88),
                (0.46, 0.81),
                (0.52, 0.73),
                (0.52, 0.47),
                (0.39, 0.36),
                (0.06, 0.36),
            ]
        for h, rad in profile:
            row = []
            for j in range(n):
                a = j * tau / n
                s = r * rad
                if rad < 0.5:
                    s *= cos(pi / 6) / cos(a % (pi / 3) - pi / 6) if ULTRA else (cos(pi / 6) if j % 2 else 1)
                row.append((s * cos(a), s * sin(a), h * r))
            rows.append(row)
        loft(rows)


def hose(points, r, ribs=True):
    """Parallel transport the section along a Catmull-Rom centreline."""
    p = np.array([points[0], *points, points[-1]], dtype=float)
    t = np.linspace(0, 1, 25, endpoint=False)[:, None]
    spans = [
        0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (-a + 3 * b - 3 * c + d) * t**3)
        for a, b, c, d in zip(p, p[1:], p[2:], p[3:])
    ]
    path = np.vstack([*spans, p[-1]])
    length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    count = max(3, round(length[-1] / (0.78 * r)))
    profile = [0.86, 1, 1, 0.86] if ribs else [1]
    n = 12 if ribs else 16
    if ULTRA:
        n = 24 if ribs else 36
        profile = [0.84, 0.86, 0.96, 1, 1, 0.96, 0.86, 0.84] if ribs else [1, 1]
    u = np.linspace(0, length[-1], len(profile) * count + 1)
    centers = np.array([np.interp(u, length, c) for c in path.T]).T
    rows = []
    for j, (p, d) in enumerate(zip(centers, np.gradient(centers, axis=0))):
        k = Vector(d).normalized()
        i = (i - k * i.dot(k)).normalized() if j else k.orthogonal().normalized()
        v = k.cross(i)
        rad = profile[j % len(profile)] * r
        rows.append([Vector(p) + rad * (i * cos(a * tau / n) + v * sin(a * tau / n)) for a in range(n)])
    loft(rows)


def shroud(a, z, r, ri, rows=3, cols=10):
    """Wrap a staggered lattice on two cylinders, stitching each individual throat."""
    h = (Vector(z) - Vector(a)).length
    step = h / rows
    hole = 0.31 * min(step, tau * ri / cols)
    verts, faces, nodes = [], [], {}

    def node(u, v, rad):
        key = (u % (cols * 4), v, rad)
        if key not in nodes:
            nodes[key] = len(verts)
            ang = (u / 4 + 0.19 * sin(pi * v / 4)) * tau / cols
            verts.append((rad * cos(ang), rad * sin(ang), v * step / 4))
        return nodes[key]

    # The outer lattice uses one shared row of vertices between adjacent cells.
    border = [
        (2, 0),
        (2, 1),
        (2, 2),
        (1, 2),
        (0, 2),
        (-1, 2),
        (-2, 2),
        (-2, 1),
        (-2, 0),
        (-2, -1),
        (-2, -2),
        (-1, -2),
        (0, -2),
        (1, -2),
        (2, -2),
        (2, -1),
    ]
    for i in range(cols):
        for j in range(rows):
            loops = []
            for rad in (r, ri):
                edges = [node(i * 4 + x, j * 4 + 2 + y, rad) for x, y in border]
                for inset in (0, 0.125):
                    rr = rad + inset * (1 if rad == ri else -1)
                    rim = range(len(verts), len(verts) + 16)
                    for k in range(16):
                        phase = k * tau / 16
                        radius = hole + 0.1 - inset
                        t = (i + 0.19 * (-1) ** j) * tau / cols + radius * cos(phase) / rr
                        verts.append((rr * cos(t), rr * sin(t), step * (j + 0.5) + radius * sin(phase)))
                    faces.extend(bridge(edges, rim))
                    edges = rim
                loops.append(rim)
            faces.extend(bridge(*loops))
    for j in (0, 4 * rows):
        faces.extend(bridge(*[[node(i, j, rad) for i in range(4 * cols)] for rad in (r, ri)]))
    with axial(a, z):
        raw(verts, faces)


def fuse(name, meshes):
    """Seal the already chamfered components, removing buried walls at the joints."""
    collection = bpy.data.collections.new(name)
    bpy.context.scene.collection.children.link(collection)
    body = bpy.data.objects.new(name, meshes[0])
    bpy.context.scene.collection.objects.link(body)
    for mesh in meshes[1:]:
        collection.objects.link(bpy.data.objects.new("component", mesh))
    join = body.modifiers.new("Seal mating surfaces", "BOOLEAN")
    join.operation = "UNION"
    join.solver = "MANIFOLD"
    join.operand_type = "COLLECTION"
    join.collection = collection
    deps = bpy.context.evaluated_depsgraph_get()
    obj = body.evaluated_get(deps)
    mesh = obj.to_mesh()
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.dissolve_degenerate(bm, edges=list(bm.edges), dist=0.0003)
    bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 3])
    bm.to_mesh(mesh)
    bm.free()
    verts = np.empty((len(mesh.vertices), 3), np.float32)
    tris = np.empty((len(mesh.loop_triangles), 3), np.uint32)
    mesh.vertices.foreach_get("co", verts.ravel())
    mesh.loop_triangles.foreach_get("vertices", tris.ravel())
    if ULTRA:
        mesh.polygons.foreach_set("use_smooth", np.ones(len(mesh.polygons), bool))
        mesh.set_sharp_from_angle(angle=radians(37))
        patch = curved_patches(mesh, verts, tris)
    obj.to_mesh_clear()
    bpy.data.batch_remove([*collection.objects, collection, body, *meshes])
    print(name, len(meshes), len(verts), len(tris), flush=True)
    return patch if ULTRA else (verts, tris)


def export_3mf(parts):
    types = '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/></Types>'
    rels = '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>'
    with ZipFile(HERE / "siege_dreadnought.3mf", "w", compression=ZIP_DEFLATED, compresslevel=3) as out:
        out.writestr("[Content_Types].xml", types)
        out.writestr("_rels/.rels", rels)
        with out.open("3D/3dmodel.model", "w") as stream:

            def write(s):
                stream.write(s.encode())

            write(
                '<model unit="millimeter" xml:lang="en-US" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02"><resources>'
            )
            for i, (name, (verts, tris)) in enumerate(parts.items(), 1):
                write(f'<object id="{i}" type="model" name="{name}"><mesh><vertices>\n')
                write("".join('<vertex x="%.9g" y="%.9g" z="%.9g"/>\n' % tuple(v) for v in verts.tolist()))
                write("</vertices><triangles>\n")
                write("".join('<triangle v1="%d" v2="%d" v3="%d"/>\n' % tuple(f) for f in tris.tolist()))
                write("</triangles></mesh></object>")
            write(
                "</resources><build>"
                + "".join(f'<item objectid="{i + 1}"/>' for i in range(len(parts)))
                + "</build></model>"
            )


def torso():
    part("Sarcophagus torso")
    # Main casting stops behind the visor. The cheeks and the lintel form a real cavity.
    box((0, 7.6, 109.5), (63, 18.8, 48), 2.3)
    box((0, 3, 91), (37, 25, 32), 2.4)
    cyl((0, 0, 68.4), (0, 0, 79), 10, 0.45, 48)
    turn((0, 0, 68), (0, 0, 69), [(0, 8), (0.42, 7.4), (0.85, 7.4), (0.85, 8.6), (0.42, 8.6)], 48)
    for z in (69.6, 72.1):
        cyl((0, 0, z), (0, 0, z + 1.65), 11.7, 0.3, 48)
    # Thick front keel, armoured lower breastplate and a vented access cover.
    prism([(-9, 69), (5, 69), (12, 76), (12, 101), (-18, 106), (-25, 86), (-22, 73)], -12.5, 12.5, "x", 1.25)
    prism([(-8, 69.5), (8, 69.5), (11, 73), (11, 97), (8, 100), (-8, 100), (-11, 97), (-11, 73)], -23.8, -14, b=0.9)
    prism([(-24.4, 84), (-26, 85), (-24.7, 99), (-22, 103), (-18, 103), (-19, 84)], -10, 10, "x", 0.68)
    box((0, -24.1, 77.7), (12.8, 1.9, 10.6), 0.65)
    for i in range(4):
        box((0, -25.34, 74.9 + 1.82 * i), (8.2, 1.12, 0.91), 0.22, (-19, 0, 0))
    for sign in (-1, 1):
        with frame((0, 0, 0), Matrix.Diagonal((sign, 1, 1))):
            # Shoulder bearing and contact land.
            cyl((28, 1, 113), (34, 1, 113), 10.85, 0.3, 40)
            turn((33.5, 1, 113), (35, 1, 113), [(0, 7.5), (0.48, 7.5), (0.9, 6.85), (0.48, 6.2), (0, 6.2)], 36)
            box((23, 1.6, 113), (20.8, 27.7, 35.6), 1.6)
            # Faceted, outward-sloped bolted front plate, with an undercut above the guns.
            profile = [
                (15.2, 99),
                (25.2, 99),
                (28.4, 95.8),
                (28.4, 89),
                (33.7, 89),
                (33.7, 128.8),
                (32, 131.5),
                (15.2, 134.8),
            ]
            prism(profile, -7.7, 15.2, b=0.92)
            with frame((0, -15, 112), (-14, 0, 0)):
                prism([(x, z - 112) for x, z in profile], -3.1, 7.5, b=0.75)
                for x, z in [(31.8, 102), (31.75, 92), (17.2, 102.2)]:
                    bolt((x, -3.1, z - 112), (0, -1, 0), 0.73)
                for z in (-6.5, 5.3):
                    box((15.24, -3.21, z), (4.5, 1.3, 5.7), 0.38)
                    box((15.9, -3.85, z), (2.7, 0.51, 4.2), 0.2)
                box((24.4, -3.1, -11.8), (17.7, 0.44, 0.67), 0.15)
                for x in (18.7, 30.9):
                    bolt((x, -3.1, 14.55), (0, -1, 0), 0.78)
            # Hinge blocks, side service rails and countersunk inspection doors.
            for z in (93, 123):
                box((32.6, 4, z), (2.1, 16, 5.5), 0.6)
                for y in (-2, 9):
                    bolt((33.65, y, z), (1, 0, 0), 0.65)
            box((24, 3, 132), (15.6, 20.8, 2.4), 0.52)
            for x in (18.2, 29.8):
                box((x, 3.8, 133.45), (1.6, 13.4, 1.56), 0.23)
            for y in (-2.4, 10):
                box((24, y, 133.57), (11.34, 1.1, 1.36), 0.23)
            for x in (19.8, 22.55, 25.3, 28.05):
                box((x, 4.1, 133.7), (1.58, 11.86, 1.35), 0.34)
            for y in (-5.1, 11.1):
                for x in (18.7, 29):
                    bolt((x, y, 133.2), (0, 0, 1))
            # Twin two-bore sponsons in trunnion cradles.
            cyl((10.2, -11, 88), (25, -11, 88), 9.2, 0.65, 36)
            for x in (13, 15.75):
                cyl((x, -11, 88), (x + 1.46, -11, 88), 10.05, 0.26, 40)
            prism(
                [(17, 81.4), (19, 79.8), (24.4, 79.8), (26.55, 82), (26.55, 93.4), (24, 96), (17, 96)],
                -22,
                -7,
                b=0.85,
            )
            box((21.65, -22.18, 87.55), (8.6, 2.2, 12.2), 0.72)
            for z in (85, 90.1):
                ring((21.5, -23, z), (21.5, -25.55, z), 2.27, 1.42, 0.19, 28)
                ring((21.5, -24.44, z), (21.5, -25, z), 2.47, 1.98, 0.09, 28)
            for x in (18.55, 24.7):
                for z in (82.85, 92.35):
                    bolt((x, -23.28, z), (0, -1, 0), 0.43)
            for z, y in ((73, -23.8), (82, -23.8), (86, -25.86), (95, -25.1)):
                bolt((7.7, y, z), (0, -1, 0), 0.66)
            # Deep jamb with an auxiliary target finder on each side.
            box((14, -8, 115), (4.8, 17, 36), 0.66)
            cyl((9.3, -1, 126.6), (9.3, -13.7, 126.6), 2.89, 0.36, 28)
            ring((9.3, -12, 126.6), (9.3, -14.5, 126.6), 2.52, 1.81, 0.12, 24)
            cyl((9.3, -13.3, 126.6), (9.3, -14.22, 126.6), 1.41, 0.4, 20)
    # Concentric stepped visor tunnel.
    ring((0, -0.8, 115), (0, -11, 115), 12.28, 10.49, 0.4, 64)
    ring((0, -10, 115), (0, -12, 115), 11.86, 10.58, 0.22, 64)
    for j in range(-5, 6):
        a = j * pi / 12
        box((11.55 * sin(a), -12.1, 115 + 11.55 * cos(a)), (1.7, 0.8, 0.88), 0.14, (0, degrees(a), 0))
    prism(
        [(-15, 129), (-9, 130), (0, 131.6), (9, 130), (15, 129), (15, 134.9), (0, 137), (-15, 134.9)],
        -17.5,
        15,
        b=0.65,
    )
    box((0, 7, 136.2), (14.2, 14.2, 2.5), 0.62)
    box((0, 7.5, 137.5), (11, 9.8, 1), 0.3)
    for y in (5, 7.55, 10.1):
        box((0, y, 138), (8.2, 1.38, 0.85), 0.17)
    for x in (-11.6, 11.6):
        for y in (-13, 12):
            bolt((x, y, 135.37), (0, 0, 1), 0.8)
    # Swept cheek guard. Its forward vertex drops to a point on the centreline.
    for sign in (-1, 1):
        rows = []
        for j in range(21):
            t = j / 20
            a = radians(64) * t
            x, y = 14.5 * sin(a), -12.55 - 14 * cos(a) + 0.21 * (1 - t) ** 14
            lo, hi = 99 + 6.6 * t, 111.38 + 3.4 * t * t
            rows.append(
                [
                    (sign * (x + dx * sin(a)), y - dx * cos(a), z)
                    for dx, z in [(-2, lo), (0.1, lo), (0.48, lo + 0.48), (0.48, hi - 0.48), (0.05, hi), (-2, hi)]
                ]
            )
        loft(rows)
        for t in (0.19, 0.58, 0.9):
            a = radians(64) * t
            bolt(
                (sign * 15 * sin(a), -12.55 - 14.48 * cos(a), 108.7 + 3.5 * t * t),
                (sign * sin(a), -cos(a), 0),
                0.68,
            )
        box((12.65 * sign, -16.5, 104), (3.1, 8.2, 15.3), 0.55)
    prism(
        [(-7.7, 94), (-4.8, 94), (-3.2, 96), (3.2, 96), (4.8, 94), (7.7, 94), (7.7, 103), (0, 99.6), (-7.7, 103)],
        -25.93,
        -21.5,
        b=0.48,
    )
    for x in (-6, 6):
        bolt((x, -25.93, 96), (0, -1, 0), 0.6)


def helmet():
    part("Helmeted sensor head")
    cyl((0, -2.16, 115), (0, -10, 115), 5.9, 0.26, 36)
    turn((0, -1.8, 115), (0, -3, 115), [(0, 4.7), (0.6, 4), (0.65, 5.4)], 32)
    with frame((0, -10.65, 115)):
        # The stepped crown terminates in an overhanging brow above a narrow slit.
        turn(
            (0, 0, 0),
            (0, 0, 1),
            [
                (-7.69, 0),
                (-7.69, 4.3),
                (-7.4, 5.5),
                (-4.25, 7.15),
                (-2.2, 7.36),
                (1.25, 7.36),
                (2.1, 7.2),
                (5, 5.2),
                (6, 0),
            ],
            48,
        )
        dome = [(1.24, 0), (1.24, 8.15), (1.65, 8.56), (2.3, 8.48)]
        dome += [(2.3 + 6.92 * sin(j * pi / 32), 8.48 * cos(j * pi / 32)) for j in range(1, 16)]
        turn((0, 0, 0), (0, 0, 1), dome + [(9.22, 0)], 56)
        for s in (-1, 1):
            with frame((0, 0, 0), Matrix.Diagonal((s, 1, 1))):
                cyl((6.3, 0, -0.8), (8.6, 0, -0.8), 3.7, 0.42, 32)
                cyl((8.1, 0, -0.8), (9.02, 0, -0.8), 2.51, 0.25, 28)
                with frame((5.64, -5.43, -2.28), (0, 0, 40)):
                    box((0, 0, 0), (3.35, 2.4, 6.9), 0.63)
                    for z in (-1.6, -0.3, 1):
                        box((0, -1.29, z), (2.13, 0.77, 0.71), 0.17, (-15, 0, 0))
                    bolt((0, -1.21, 2.44), (0, -1, 0), 0.43)
                with frame((2.36, -7.32, 0), (0, 0, 19)):
                    box((0, -0.45, 1.53), (6.1, 2.5, 1.27), 0.27, (0, -6, 0))
                    box((0, -0.3, -1.2), (6.1, 2.22, 0.93), 0.2, (0, -4, 0))

        prism(
            [(-4.85, -1.05), (0, -1.51), (4.85, -1.05), (3.2, -5.6), (0, -7.2), (-3.2, -5.6)], -7.93, -4.5, b=0.44
        )
        for x in (-1.7, 0, 1.7):
            box((x, -8.04, -3.65), (0.83, 0.88, 2.94), 0.23)
        prism(
            [(-7.46, 5.1), (-6.45, 7.15), (-4, 8.95), (-1.9, 9.75), (2.8, 9.5), (3.4, 7.8), (-1.4, 6.7)],
            -2.1,
            2.1,
            "x",
            0.36,
        )


def arm_shoulder():
    cyl((34.4, 1, 113), (45.1, 1, 113), 9.25, b=0.28, n=28)
    ring((36.15, 1, 113), (39.0, 1, 113), 10.1, 8.55, n=24)
    ring((39.5, 1, 113), (43.2, 1, 113), 10.35, 8.6, n=24)
    for angle in range(0, 360, 45):
        y = 1 + 9.35 * cos(radians(angle))
        z = 113 + 9.35 * sin(radians(angle))
        box((37.55, y, z), (2.25, 2.45, 1.7), b=0.25, rot=(angle, 0, 0))

    silhouette = [
        (38.1, 105.0),
        (40.2, 128.5),
        (44.7, 131.0),
        (50.0, 127.4),
        (57.4, 114.2),
        (61.4, 102.8),
        (55.9, 98.6),
        (46.7, 98.4),
    ]
    sections = [(-16.0, 0.88), (-12.7, 1.0), (10.6, 1.0), (15.5, 0.88)]
    vertices = [(49 + (x - 49) * scale, y, 114 + (z - 114) * scale) for y, scale in sections for x, z in silhouette]
    width = len(silhouette)
    faces = [tuple(reversed(range(width)))]
    for section in range(len(sections) - 1):
        for i in range(width):
            j = (i + 1) % width
            faces.append(
                (section * width + i, section * width + j, (section + 1) * width + j, (section + 1) * width + i)
            )
    faces.append(tuple(range(len(vertices) - width, len(vertices))))
    raw(vertices, faces, b=0.48)

    prism(
        [
            (40.35, 106),
            (42.2, 126.9),
            (45.0, 128.8),
            (49.0, 125.8),
            (55.8, 113.1),
            (58.8, 104.0),
            (55.0, 101.2),
            (47.4, 100.7),
        ],
        -16.85,
        -15.53,
        b=0.33,
    )
    for x, z in [(41.65, 106.9), (43.45, 125.7), (49.0, 124.25), (56.9, 104.9), (48.4, 102.15)]:
        bolt((x, -16.85, z), (0, -1, 0), 0.65)

    with frame((60.05, 0, 106.4), (0, -18.7, 0)):
        prism(
            [(-8, -2.8), (-7.15, 3.05), (7.4, 3.05), (8, -2.15), (6.6, -4.25), (-6.6, -4.25)],
            -1.35,
            0.95,
            axis="x",
            b=0.36,
        )
        for y, z in [(-6.0, 1.55), (6.1, 1.55), (-5.85, -2.75), (5.8, -2.75)]:
            bolt((0.95, y, z), (1, 0, 0), 0.56)

    prism(
        [(42.4, 104.9), (46.4, 99.1), (56.7, 98.3), (57.5, 96.35), (47.1, 95.05), (42.45, 99.15)],
        -13.9,
        11.6,
        b=0.55,
    )
    box((45.1, 13.65, 122.2), (7.3, 3.35, 6.4), b=0.62, rot=(0, 14, 0))
    bolt((45.6, 15.36, 122.45), (0, 1, 0), 0.65)
    with frame((56.1, 0, 115.9), (0, -27, 0)):
        for y in (-10.9, 10.9):
            box((0.94, y, 0.45), (1.65, 2.77, 14.92), b=0.34)
            for z in (-5.53, 6.16):
                bolt((1.71, y, z), (1, 0, 0), 0.61)
        for z in (-3.82, -1.2, 1.42, 4.04):
            box((0.82, 0, z), (1.88, 10.65, 1.5), b=0.32)
    for y in [-8.8, 0, 8.9]:
        box((47.2, y, 97.25), (5.4, 3.45, 3.4), b=0.32)


def arm_elbow(x, z):
    prism(
        [
            (42.35, 103.4),
            (51.0, 104.8),
            (x + 5.3, z + 4.1),
            (x + 4.3, z - 5.45),
            (x - 5.1, z - 4.2),
            (x - 5.8, z + 3.1),
        ],
        -6.0,
        6.4,
        b=0.68,
    )
    cyl((x - 7.65, 0.3, z), (x + 7.95, 0.3, z), 6.7, n=24)
    turn(
        (x + 7.3, 0.3, z),
        (x + 9.9, 0.3, z),
        [
            (0, 0),
            (0, 5.8),
            (0.65, 5.8),
            (0.88, 5.22),
            (1.72, 5.22),
            (1.95, 4.75),
            (2.35, 4.75),
            (2.6, 4.45),
            (2.6, 0),
        ],
        n=24,
    )
    ring((x + 9.6, 0.3, z), (x + 10.1, 0.3, z), 3.7, 3.05, b=0.08)
    bolt((x + 9.88, 0.3, z), (1, 0, 0), 1.22)
    for angle in range(0, 360, 90):
        y, dz = (4.38 * cos(radians(angle)), 4.38 * sin(radians(angle)))
        bolt((x + 9.62, 0.3 + y, z + dz), (1, 0, 0), 0.49)

    with frame((x, -6.2, z + 5.6), (0, -15, 0)):
        box((0, 0, 0), (8.75, 4.45, 7.65), b=0.56)
        box((0, -2.25, 0.4), (4.65, 1.1, 4.55), b=0.27)
        for px in (-3.15, 3.15):
            bolt((px, -2.24, 1.85), (0, -1, 0), 0.53)


def arm_ammunition():
    belt = [
        (55.1 + 9.7 * cos(radians(deg)), -5.05 + 0.55 * sin(radians(deg)), 68.15 - 12.52 * sin(radians(deg)))
        for deg in range(0, 181, 12)
    ]
    hose(belt, 0.72, ribs=False)
    for deg, center in zip(range(0, 181, 12), belt):
        theta = radians(deg)
        rotation = degrees(atan2(12.52 * cos(theta), -9.7 * sin(theta)))
        with frame(center, (0, rotation, 0)):
            turn(
                (0, 2.9, 0),
                (0, -3.1, 0),
                [
                    (0, 0),
                    (0, 0.85),
                    (0.24, 1.02),
                    (0.72, 1.02),
                    (0.85, 0.86),
                    (1.0, 1.0),
                    (4.39, 1.0),
                    (4.6, 0.91),
                    (5.0, 0.91),
                    (5.35, 0.61),
                    (5.83, 0.39),
                    (6, 0.22),
                    (6, 0),
                ],
                n=12,
            )
            ring((0, 2.58, 0), (0, 3.15, 0), 0.59, 0.27, b=0.06, n=12)
            if ULTRA:
                cyl((0, 2.77, 0), (0, 3.09, 0), 0.21, 0.04, 12)
                for side in (-1, 1):
                    bolt((0, -0.96, side * 1.24), (0, 0, side), 0.31)
            for y in [-0.96, 1.26]:
                box((0, y, 0), (2.42, 0.88, 2.5), b=0.14)


def arm_autocannon():
    arm_shoulder()
    arm_elbow(48.8, 92.15)
    prism([(43.0, 89.2), (48.4, 93.6), (55.2, 89.8), (59.4, 84.4), (54.75, 80.4), (45.15, 82.4)], -6.7, 5.9, b=0.8)
    prism(
        [
            (42.55, 74.4),
            (44.55, 84.65),
            (48.15, 88.15),
            (57.6, 88.05),
            (62.45, 83.3),
            (62.9, 72.55),
            (58.25, 67.15),
            (46.9, 67.35),
        ],
        -19.75,
        11.25,
        b=0.86,
    )
    prism(
        [
            (45.15, 76.1),
            (46.2, 84.2),
            (49.1, 86.8),
            (57.15, 86.8),
            (60.95, 82.65),
            (60.35, 73.1),
            (56.6, 69.45),
            (48.05, 69.45),
        ],
        -21.2,
        -19.2,
        b=0.47,
    )
    box((53.3, -11.2, 88.15), (10.5, 13.2, 1.6), b=0.44)
    box((59.05, -11.75, 88.55), (2.7, 5.65, 1.8), b=0.4)
    bolt((54.8, -15.6, 88.94), (0, 0, 1), 0.55)
    bolt((48.8, -7.06, 88.94), (0, 0, 1), 0.55)

    box((61.5, -9.0, 82.4), (3.4, 17.4, 5.1), b=0.45)
    for y in [-15.6, -3.2]:
        bolt((63.2, y, 82.6), (1, 0, 0), 0.65)
    box((63.05, -9.5, 83.4), (1.9, 7.2, 3.1), b=0.4)
    for y in [-11.9, -10.3, -8.7, -7.1]:
        box((64.06, y, 83.4), (0.7, 0.63, 2.35), b=0.15)

    turn(
        (52.4, 10.4, 77.0),
        (52.4, 20.25, 77.0),
        [
            (0, 0),
            (0, 8.05),
            (1.85, 8.05),
            (2.6, 6.5),
            (7.45, 6.5),
            (8.55, 5.78),
            (9.5, 5.78),
            (9.85, 5.07),
            (9.85, 0),
        ],
        n=24,
    )
    for angle in range(0, 360, 30):
        with frame((52.4, 15.8, 77), (0, angle, 0)):
            box((0, 0, 6.64), (1, 4.15, 1.36), b=0.24)
    bolt((52.4, 20.24, 77), (0, 1, 0), 1.37)

    turn(
        (61.0, -11.2, 72.1),
        (61.0, 11.45, 72.1),
        [
            (0, 0),
            (0, 5.6),
            (0.7, 6.7),
            (2.0, 7.35),
            (4.1, 7.35),
            (4.65, 6.87),
            (15.0, 6.87),
            (15.5, 7.35),
            (18.2, 7.35),
            (20.6, 6.95),
            (22.65, 5.25),
            (22.65, 0),
        ],
        n=28,
    )
    for y in [-7.8, 4.35]:
        ring((61, y, 72.1), (61, y + 1.5, 72.1), 7.73, 6.55, n=24)
        for angle in range(-64, 66, 26):
            with frame((61, y + 0.75, 72.1), (0, angle, 0)):
                box((7.57, 0, 0), (1.23, 2.05, 1.63), b=0.24)
    cyl((61, -12.06, 72.1), (61, -10.78, 72.1), 5.31, n=24)
    ring((61, -12.24, 72.1), (61, -11.8, 72.1), 4.45, 3.84, n=20)
    for angle in range(0, 360, 120):
        x = 61 + 3.03 * cos(radians(angle))
        z = 72.1 + 3.03 * sin(radians(angle))
        bolt((x, -12.06, z), (0, -1, 0), 0.51)
    arm_ammunition()

    turn(
        (52.3, -19.85, 77),
        (52.3, -28.15, 77),
        [
            (0, 0),
            (0, 8.9),
            (1.15, 8.9),
            (2.1, 8.05),
            (3.14, 8.05),
            (3.45, 7.48),
            (4.35, 7.48),
            (4.62, 8.05),
            (5.79, 8.05),
            (6.2, 7.38),
            (8.0, 7.38),
            (8.3, 7.08),
            (8.3, 0),
        ],
        n=32,
    )
    for angle in range(0, 360, 60):
        x = 52.3 + 4.1 * cos(radians(angle))
        z = 77 + 4.1 * sin(radians(angle))
        ring((x, -54.95, z), (x, -27.37, z), 1.77, 0.973, b=0.15, n=20)
        ring((x, -54.4, z), (x, -52.75, z), 1.97, 1.55, b=0.12, n=20)
    for y in [-51.1, -39.7]:
        ring((52.3, y - 1.23, 77), (52.3, y + 1.23, 77), 7.82, 5.36, b=0.19, n=32)
    shroud((52.3, -51.45, 77), (52.3, -39.27, 77), 7.6, 6.01, rows=3, cols=10)
    prism(
        [(45.6, 69.95), (46.4, 68.7), (58.8, 68.7), (59.5, 70.0), (58.35, 71.2), (46.55, 71.2)],
        -54.32,
        -20.55,
        b=0.29,
    )
    box((52.45, -54.23, 69.85), (8.5, 1.84, 2.25), b=0.42)


def arm_talon(angle):
    with frame((0, 0, 0), Euler((0, 0, radians(angle))).to_matrix() @ Matrix.Rotation(radians(-10), 3, "Y")):
        prism(
            [(6.45, 3.6), (9.35, 3.85), (11.8, 1.5), (12.3, -3.5), (10.7, -7.9), (7.68, -7.6), (6.45, -4.1)],
            -2.8,
            2.8,
            b=0.52,
        )
        prism(
            [
                (7.7, -4.0),
                (10.92, -4.85),
                (12.5, -8.15),
                (12.05, -12.1),
                (10.5, -14.1),
                (8.2, -13.05),
                (7.35, -8.15),
            ],
            -2.45,
            2.45,
            b=0.43,
        )
        prism(
            [
                (8.2, -11.25),
                (11.1, -11.3),
                (12.0, -13.5),
                (11.55, -16.4),
                (9.14, -19.55),
                (5.86, -21.55),
                (6.86, -18.85),
                (8.05, -15.55),
            ],
            -2.12,
            2.12,
            b=0.28,
        )
        prism([(9.0, -13.35), (8.67, -15.7), (6.65, -16.85), (6.55, -15.6), (7.08, -13.9)], -1.16, 1.16, b=0.2)
        for x, z, radius in [(9.9, -4.62, 2.11), (10.0, -12.25, 1.77)]:
            cyl((x, -3.2, z), (x, 3.2, z), radius, b=0.17, n=20)
            for side in (-1, 1):
                ring((x, side * 2.94, z), (x, side * 3.48, z), radius * 0.82, radius * 0.57, b=0.07, n=16)
                bolt((x, side * 3.18, z), (0, side, 0), radius * 0.39)
        cyl((8.84, 2.94, 4.8), (10.12, 3.26, -3.05), 1.04, n=24)
        cyl((9.74, 3.16, -0.72), (9.94, 3.22, -1.78), 1.28, n=24)
        cyl((9.84, 3.21, -1.68), (10.7, 2.87, -6.7), 0.67, b=0.09, n=16)
        prism([(9.15, -13.4), (11.0, -13.68), (10.66, -16.07), (8.36, -18.89), (8.55, -16.63)], 1.8, 2.45, b=0.16)


def arm_claw():
    arm_shoulder()
    arm_elbow(52, 94.2)
    prism([(44.5, 93.9), (50.15, 97.3), (56.75, 94.5), (59.0, 85.65), (55.45, 80.7), (47, 84.5)], -5.6, 5.3, b=0.67)
    hose(
        [(58.4, 8.47, 106.4), (64.25, 8.42, 99.35), (65.82, 7.1, 93.1), (66.3, 1.95, 87.6), (61.6, -6.1, 80.4)],
        1.45,
    )
    with frame((54.5, -14.2, 75.5), (-48, -5, 0)):
        turn(
            (0, 0, -4.6),
            (0, 0, 18.2),
            [
                (0, 0),
                (0, 6.0),
                (1.25, 7.4),
                (3.8, 8.8),
                (4.62, 10.45),
                (5.35, 11.28),
                (7.0, 11.6),
                (13.05, 11.2),
                (17.4, 9.78),
                (18.5, 8.75),
                (20.1, 8.25),
                (21.5, 6.75),
                (22.8, 6.75),
                (22.8, 0),
            ],
            n=56,
        )
        ring((0, 0, 1.24), (0, 0, 3.13), 11.91, 10.2, b=0.21, n=52)
        ring((0, 0, 12.35), (0, 0, 13.75), 10.52, 8.65, b=0.16, n=48)
        cyl((0, 0, -6.75), (0, 0, -3.87), 4.7, b=0.3, n=24)
        ring((0, 0, -7.45), (0, 0, -6.42), 4.07, 3.1, b=0.13, n=24)
        cyl((0, 0, -7.32), (0, 0, -5.62), 2.23, b=0.22, n=20)
        bolt((0, 0, -7.31), (0, 0, -1), 1.17)
        for angle in [-72, 30, 176]:
            arm_talon(angle)
        for angle in [-153, -29, 90]:
            with frame((0, 0, 0), (0, 0, angle)):
                bolt((11.55, 0, 2.9), (1, 0, 0), 0.72)
                bolt((9.51, 0, 12.65), (1, 0, 0.24), 0.65)
        box((7.85, 7.05, 6.8), (4.1, 7.75, 7.1), b=0.58, rot=(0, 0, 41))
        with frame((9.14, 8.3, 6.66), (0, 0, 40)):
            for z in [3.3, 0.65, -2.0]:
                box((0, 0, z), (2.0, 5.3, 1.13), b=0.22)

        box((0.8, 8.75, -0.5), (8.1, 8.5, 7.7), b=0.61)
        turn(
            (0.8, 11.05, 1.1),
            (0.8, 11.05, -27.2),
            [
                (0, 0),
                (0, 4.1),
                (2.4, 4.1),
                (3.9, 3.37),
                (8.8, 3.37),
                (9.32, 4.03),
                (11.2, 4.03),
                (12.4, 1.62),
                (25.8, 1.62),
                (26.45, 2.1),
                (27.7, 2.1),
                (28.3, 1.67),
                (28.3, 1.22),
                (28.12, 1),
                (25.2, 1),
                (25.2, 0),
            ],
            n=24,
        )
        shroud((0.8, 11.05, -9.55), (0.8, 11.05, -21.55), 4.23, 2.94, rows=3, cols=8)
        ring((0.8, 11.05, -22.45), (0.8, 11.05, -20.72), 4.4, 1.26, b=0.14, n=24)
        ring((0.8, 11.05, -24.2), (0.8, 11.05, -22.1), 3.15, 1.28, b=0.14, n=24)


def arms():
    part("Rotary autocannon")
    with frame((0, 0, 0), Matrix.Diagonal((-1, 1, 1))):
        arm_autocannon()
    part("Siege power claw")
    arm_claw()


def reactor():
    part("Reactor power pack")
    box((0, 21.8, 108), (51, 8.8, 42), 1.85)
    box((0, 27, 109), (20, 9, 38), 1.55)
    for x in range(-8, 9, 2):
        box((x, 31.75, 110), (1.2, 2.25, 28), 0.3)
    for z in (97, 111, 123):
        box((0, 32.45, z), (19, 1.58, 1.75), 0.36)
    for sign in (-1, 1):
        with frame((0, 0, 0), Matrix.Diagonal((sign, 1, 1))):
            for z in (94, 121):
                turn((16, 17, z), (16, 19, z), [(0, 4.7), (0.7, 3.8), (0.7, 5.6)], 28)
            prism(
                [(9.5, 91), (11.3, 87), (24, 87), (27.5, 90), (27.5, 123), (25.5, 127.6), (10, 127.6)],
                17.65,
                29.3,
                b=1.02,
            )
            for i in range(6):
                box((27.5, 23.3, 98 + i * 4.15), (1.87, 8.4, 1.77), 0.44)
            # Opposed turbines with annular fan recesses and radial stators.
            cyl((18, 28, 111), (18, 31.75, 111), 9.9, 0.45, 48)
            ring((18, 30, 111), (18, 34.4, 111), 9.67, 7.8, 0.26, 48)
            ring((18, 32, 111), (18, 34.65, 111), 8.43, 7.52, 0.17, 48)
            for j in range(16):
                with frame((18, 31.65, 111), (0, j * 22.5, 0)):
                    box((0, 0.63, 5.28), (1.44, 2.13, 5.55), 0.26, (0, 14, 24))
            cyl((18, 31, 111), (18, 34.6, 111), 3.7, 0.36, 36)
            bolt((18, 34.6, 111), (0, 1, 0), 1.8)
            for z in (92.4, 95.3, 98.2):
                box((18, 29.6, z), (13, 2.1, 1.4), 0.25, (17, 0, 0))
            with frame((17.5, 23.9, 123), (-9, 4, 0)):
                cyl((0, 0, 0), (0, 0, 8.95), 6.65, 0.42, 40)
                ring((0, 0, 6.65), (0, 0, 9.3), 7.05, 4.1, 0.33, 40)
                shroud((0, 0, 8.45), (0, 0, 19.65), 5.58, 4.37, 3, 9)
                ring((0, 0, 18.9), (0, 0, 20.68), 5.81, 3.53, 0.21, 40)
                ring((0, 0, 20.3), (0, 0, 21.62), 4.4, 3.66, 0.14, 40)
                for j in range(8):
                    a = j * pi / 4
                    bolt((6.2 * cos(a), 6.2 * sin(a), 9.23), (0, 0, 1), 0.47)
            hose([(23, 23, 91), (23, 24, 83), (18, 25, 78), (11, 24, 78), (7, 20.5, 82), (7, 19.9, 91)], 2.58)
            hose([(16, 22, 90), (15.4, 22, 84), (12.3, 21.6, 81.7), (9.3, 21.6, 84), (9.1, 21, 90)], 1.39)
            for x, y, r in ((23, 23, 3.45), (7, 20.6, 3.25), (16, 22, 2.19)):
                cyl((x, y, 84.8), (x, y, 89.65), r, 0.31, 28)
                cyl((x, y, 84.5), (x, y, 85.86), r * 1.1, 0.18, 12)


def legs():
    part("Armored walker legs")

    def armor(center, sections, sweep, wall, corner=0.8):
        steps = 34
        stride = steps + 1
        rows = len(sections)
        vertices = []
        for inset in (0, wall):
            for row, (height, half_width, depth) in enumerate(sections):
                cx, cy = center(height)
                for step in range(stride):
                    edge = 2 * step / steps - 1
                    angle = radians(sweep) * edge
                    z = height + corner * (1 - 2 * row / (rows - 1)) * edge**6
                    vertices.append((cx + (half_width - inset) * sin(angle), cy - (depth - inset) * cos(angle), z))
        faces = []
        inner = stride * rows
        for row in range(rows - 1):
            for step in range(steps):
                i = row * stride + step
                face = (i, i + 1, i + stride + 1, i + stride)
                faces.append(face)
                faces.append(tuple(index + inner for index in reversed(face)))
        for step in range(steps):
            bottom = step
            top = (rows - 1) * stride + step
            faces.append((bottom + 1, bottom, bottom + inner, bottom + inner + 1))
            faces.append((top, top + 1, top + inner + 1, top + inner))
        for row in range(rows - 1):
            start = row * stride
            end = start + steps
            faces.append((start, start + stride, start + stride + inner, start + inner))
            faces.append((end + stride, end, end + inner, end + stride + inner))
        raw(vertices, faces)

    def octagon(width, front, rear, chamfer):
        side = width / 2
        return [
            (-side + chamfer, front),
            (side - chamfer, front),
            (side, front + chamfer),
            (side, rear - chamfer),
            (side - chamfer, rear),
            (-side + chamfer, rear),
            (-side, rear - chamfer),
            (-side, front + chamfer),
        ]

    def wedge(bottom, top, sole_z, front_z, rear_z, bevel, sole_rise=0):
        front = bottom[0][1]
        depth = bottom[4][1] - front
        vertices = [(x, y, sole_z + sole_rise * (y - front) / depth) for x, y in bottom]
        for x, y in top:
            fraction = (y - top[0][1]) / (top[4][1] - top[0][1])
            vertices.append((x, y, front_z + fraction * (rear_z - front_z)))
        faces = [tuple(reversed(range(8))), tuple(range(8, 16))]
        for i in range(8):
            j = (i + 1) % 8
            faces.append((i, j, j + 8, i + 8))
        raw(vertices, faces, b=bevel)

    def toe(center, yaw, width, length):
        with frame(center, (0, 0, yaw)):
            sole = octagon(width, -length * 0.62, length * 0.38, 1.15)
            tread = octagon(width - 0.45, -length * 0.62 + 0.18, length * 0.38 - 0.14, 1.03)
            armor_top = octagon(width - 2.15, -length * 0.62 + 2.0, length * 0.38 - 0.22, 0.8)
            wedge(sole, sole, 7.0, 8.6, 8.85, 0.24, sole_rise=0.36)
            wedge(tread, armor_top, 8.25, 10.1, 13.95, 0.36)
            crest_front = -length * 0.62 + 1.9
            crest_back = crest_front + 4.1
            ridge = octagon(width - 3.65, crest_front, crest_back, 0.62)
            crest = octagon(width - 4.15, crest_front + 0.12, crest_back - 0.14, 0.55)
            wedge(ridge, crest, 9.83, 10.64, 10.99 + 15.9 / length, 0.12)
            for x in (-width * 0.26, width * 0.26):
                bolt((x, length * 0.38 - 0.97, 13.41), (0, -0.37, 1), 0.53)
                box((x, -length * 0.62 + 0.25, 7.83), (1.25, 0.74, 0.84), 0.12)

    def axis_frame(low, high):
        up = (Vector(high) - Vector(low)).normalized()
        right = Vector((0, 1, 0)).cross(up).normalized()
        rear = up.cross(right)
        return Matrix((right, rear, up)).transposed()

    def bearing(y, z, lo, hi, radius):
        cyl((lo, y, z), (hi, y, z), radius - 1.13, 0.14, 28)
        ring((lo + 0.24, y, z), (lo + 1.57, y, z), radius, radius - 1.65, 0.18, 30)
        ring((hi - 1.71, y, z), (hi - 0.14, y, z), radius - 0.25, radius - 1.43, 0.19, 30)

    def ram(low, high, radius):
        length = (Vector(high) - Vector(low)).length
        with frame(low, axis_frame(low, high)):
            turn(
                (0, 0, 0),
                (0, 0, length),
                [
                    (0, 0),
                    (0, radius - 0.2),
                    (0.32, radius),
                    (length * 0.64, radius),
                    (length * 0.68, radius - 0.22),
                    (length * 0.68, 0),
                ],
                n=24,
            )
            cyl((0, 0, length * 0.57), (0, 0, length), radius * 0.49, 0.12, 24)
            for offset in (0.65, length * 0.66 - 0.82):
                ring((0, 0, offset), (0, 0, offset + 0.73), radius + 0.31, radius - 0.43, 0.11, 24)

    box((0, 0.14, 61.0), (25.8, 15.0, 9.3), 1.2)
    cyl((-19.9, 0, 61.9), (19.9, 0, 61.9), 4.95, 0.24, 32)
    cyl((0, 0, 64.7), (0, 0, 66.92), 9.94, 0.38, 36)
    ring((0, 0, 65.5), (0, 0, 67.21), 10.37, 8.84, 0.16, 36)
    cyl((0, 0, 66.39), (0, 0, 68.0), 9.34, 0.16, 36)
    prism(
        [
            (-7.3, 46.0),
            (7.3, 46.0),
            (8.3, 49.4),
            (8.4, 57.4),
            (6.2, 60.7),
            (-6.2, 60.7),
            (-8.4, 57.4),
            (-8.3, 49.4),
        ],
        -10.0,
        -4.98,
        b=0.59,
    )
    prism(
        [
            (-6.3, 46.1),
            (6.3, 46.1),
            (7.08, 49.2),
            (7.07, 56.75),
            (5.5, 58.86),
            (-5.5, 58.86),
            (-7.07, 56.75),
            (-7.08, 49.2),
        ],
        -11.42,
        -9.43,
        b=0.37,
    )
    box((0, -11.56, 52.13), (7.64, 0.75, 4.95), 0.28)
    for z in (50.39, 51.58, 52.77, 53.96):
        box((0, -12.06, z), (6.67, 0.68, 0.69), 0.14)
    for s in (-1, 1):
        for x, z in ((5.69, 48.47), (5.78, 55.84), (3.44, 58.08)):
            bolt((s * x, -11.38, z), (0, -1, 0), 0.57)
    box((0, 6.95, 59.72), (15.8, 4, 6.9), 0.57)
    box((0, 8.82, 59.72), (10.4, 1.8, 4.47), 0.31)
    for x in (-4.2, -2.1, 0, 2.1, 4.2):
        box((x, 9.65, 59.75), (0.8, 0.96, 3.04), 0.13)

    def thigh_center(z):
        return (17 + (62 - z) * 11 / 19, (z - 62) * 3 / 19)

    def shin_center(z):
        return (32 - (z - 19) / 6, -0.75 - (z - 19) * 0.094)

    for side in (-1, 1):
        with frame((0, 0, 0), Matrix.Diagonal((side, 1, 1))):
            hip = (17, 0, 62)
            knee = (28, -3, 43)
            ankle = (32, -0.15, 18.75)
            bearing(0, 61.9, 10.9, 24.9, 5.86)
            ring((12.65, 0, 61.9), (14.2, 0, 61.9), 5.45, 4.47, 0.12, 26)
            ring((14.61, 0, 61.9), (15.64, 0, 61.9), 5.37, 4.45, 0.15, 26)
            cyl((24.25, 0, 61.9), (25.82, 0, 61.9), 4.13, 0.22, 26)
            ring((25.36, 0, 61.9), (25.98, 0, 61.9), 3.43, 2.52, 0.1, 24)
            for y, z in ((0, 64.1), (1.91, 60.8), (-1.91, 60.8)):
                bolt((25.74, y, z), (1, 0, 0), 0.48)

            with frame(hip, axis_frame(knee, hip)):
                box((0, 0, -10.4), (10.2, 9.9, 18.74), 0.94)
                box((0, 0.23, -15.36), (12.95, 8.82, 10.77), 0.62)
                box((0, -4.34, -12.1), (8.24, 2.52, 10.86), 0.56)
                box((0, -5.52, -12.2), (6.15, 1.12, 7.88), 0.26)
                for x in (-1.96, 1.96):
                    for z in (-9.27, -14.41):
                        bolt((x, -6.06, z), (0, -1, 0), 0.49)
                for x in (-5.3, 5.3):
                    box((x, 1.5, -12.0), (2.05, 5.5, 11.1), 0.43)
                    box((x, 3.89, -13.1), (1.5, 1.3, 8.1), 0.19)

            armor(
                thigh_center,
                [
                    (55.56, 6.35, 6.1),
                    (56.2, 7.06, 7.17),
                    (57.35, 7.2, 7.66),
                    (64.73, 6.37, 7.39),
                    (66.4, 5.54, 6.8),
                    (67.42, 4.72, 5.77),
                ],
                112,
                1.58,
            )
            box((17.91, -3.42, 61.12), (3.12, 6.48, 4.07), 0.58, (2, 0, 0))
            armor(
                thigh_center,
                [(56.29, 7.09, 7.38), (56.63, 7.45, 7.86), (57.14, 7.39, 7.89), (57.47, 7.19, 7.68)],
                105,
                0.76,
                0.15,
            )
            bolt((14.65, -6.73, 59.53), (-0.58, -1, 0), 0.51)
            bolt((22.65, -6.44, 59.53), (0.63, -1, 0), 0.51)
            ram((15.9, 4.4, 58.17), (25.66, 4.1, 46.02), 2.05)
            hose(
                [
                    (7.2, 7.7, 59.9),
                    (12.8, 8.57, 57.0),
                    (17.07, 8.41, 52.3),
                    (22.65, 8.0, 49.85),
                    (25.83, 4.68, 48.47),
                ],
                0.87,
            )
            hose(
                [
                    (6.7, -4.21, 54.45),
                    (9.52, -2.59, 52.15),
                    (14.1, -2.0, 52.91),
                    (17.11, -1.03, 55.68),
                    (19.8, 0, 56.22),
                ],
                0.94,
            )
            cyl((7.38, -3.45, 53.77), (10.58, -2.54, 52.25), 1.39, 0.16, 18)
            cyl((15.82, -1.5, 54.03), (17.43, -1.01, 55.77), 1.28, 0.15, 18)

            with frame(ankle, axis_frame(ankle, knee)):
                box((0, 0, 12.63), (10.2, 10.7, 22.94), 0.77)
                box((0.2, 0, 3.52), (13.2, 9.2, 6.6), 0.65)
                box((0.2, 0, 21.63), (14.0, 9.54, 6.94), 0.63)
                box((0, 4.74, 11.7), (8.37, 2.21, 16.65), 0.44)
                for z in (6.1, 9.54, 12.98, 16.42):
                    box((0, 5.84, z), (6.57, 1.06, 1.34), 0.22)
                for x in (-2.65, 2.65):
                    cyl((x, 6.62, 4.56), (x, 6.62, 22.4), 1.12, 0.15, 20)

            bearing(-3, 43, 19.87, 36.8, 5.85)
            for end in (-1, 1):
                x = 28.36 + end * 8.38
                cyl((x - 0.48, -3, 43), (x + 0.64, -3, 43), 4.01, 0.17, 28)
                ring((x - 0.46, -3, 43), (x + 0.66, -3, 43), 3.49, 2.49, 0.1, 28)
                bolt((x + end * 0.59, -3, 43), (end, 0, 0), 1.04)
                for angle in (30, 150, 270):
                    y = -3 + 2.51 * cos(radians(angle))
                    z = 43 + 2.51 * sin(radians(angle))
                    bolt((x + end * 0.58, y, z), (end, 0, 0), 0.41)
            box((28.56, -6.32, 40.55), (5.16, 8.79, 7.28), 0.58, (2, 3, 0))
            armor(
                shin_center,
                [
                    (30.87, 7.03, 8.06),
                    (31.67, 8.39, 8.93),
                    (33.4, 9.11, 9.28),
                    (39.82, 9.31, 8.93),
                    (45.35, 8.21, 8.02),
                    (47.74, 6.73, 7.18),
                    (48.31, 5.21, 6.24),
                ],
                101,
                1.54,
                1.05,
            )
            armor(
                shin_center,
                [(31.76, 8.45, 9.12), (32.22, 8.97, 9.6), (33.02, 9.18, 9.59), (33.46, 9.11, 9.28)],
                93,
                0.82,
                0.56,
            )
            for x, y, z, d in (
                (23.87, -10.23, 45.57, (-0.6, -1, 0.1)),
                (32.79, -9.51, 45.17, (0.6, -1, 0.1)),
                (24.36, -9.78, 34.15, (-0.68, -1, 0)),
                (34.68, -9.72, 34.15, (0.68, -1, 0)),
            ):
                bolt((x, y, z), d, 0.52)

            box((31.51, -1.02, 23.25), (14.25, 9.7, 12.54), 0.77, (2, -3, 0))
            box((31.36, -5.4, 23.25), (4.43, 10.1, 6.9), 0.54, (2, -3, 0))
            armor(
                shin_center,
                [
                    (13.45, 9.31, 7.71),
                    (14.46, 10.5, 8.73),
                    (16.15, 11.6, 9.59),
                    (20.8, 11.31, 10.14),
                    (28.61, 9.96, 9.3),
                    (33.01, 8.49, 8.31),
                    (34.06, 7.78, 7.21),
                ],
                113,
                1.5,
                0.75,
            )
            armor(
                shin_center,
                [(13.83, 9.94, 8.28), (14.25, 10.37, 8.77), (15.2, 11.15, 9.45), (15.6, 11.25, 9.41)],
                109,
                0.82,
                0.56,
            )
            for angle in (-57, -22, 20, 53):
                a = radians(angle)
                z = 17.17 + 0.32 * abs(sin(a))
                x, y = shin_center(z)
                bolt((x + 11.52 * sin(a), y - 9.73 * cos(a), z), (sin(a), -cos(a), -0.13), 0.55)
            for x, y in ((27.36, -10.43), (34.0, -10.27)):
                bolt((x, y, 28.55), (0.2 * (x - 30.7), -1, 0), 0.49)

            for x in (27.8, 35.2):
                with frame((x, 3.72, 18.64), (0, -8, 0)):
                    box((0, 2.0, 0), (4.39, 5.9, 4.32), 0.52)
                    cyl((-2.37, 3.61, 0), (2.32, 3.61, 0), 1.52, 0.14, 22)
                    for end in (-1, 1):
                        bolt((end * 2.14, 3.61, 0), (end, 0, 0), 0.59)
                upper = (x - 3.82, 3.22, 36.78)
                box((upper[0], upper[1], upper[2]), (4.4, 6.1, 4.41), 0.5)
                ram((x, 7.41, 18.93), (upper[0], 5.77, 37.41), 1.85)
                cyl((upper[0] - 2.41, 5.37, 37.05), (upper[0] + 2.46, 5.37, 37.05), 1.7, 0.13, 24)
            hose(
                [
                    (33.27, 4.38, 37.34),
                    (36.93, 5.21, 34.43),
                    (38.38, 6.09, 28.85),
                    (37.21, 7.38, 24.62),
                    (34.36, 5.13, 22.4),
                ],
                0.94,
            )
            hose(
                [
                    (25.14, 1.13, 35.96),
                    (22.52, 4.04, 30.23),
                    (24.22, 5.66, 25.25),
                    (26.46, 6.62, 21.14),
                    (27.7, 6.2, 19.1),
                ],
                0.82,
            )

            with frame((32, 0, 0), (0, 0, 14)):
                prism([(-1.3, 7.28), (-0.8, 6.8), (-0.3, 7.28)], -6.6, 6.6, axis="x", b=0)
                prism(octagon(17.79, -6.1, 6.57, 2.06), 7.02, 9.64, axis="z", b=0.35)
                box((0, 0.18, 11.89), (17.03, 10.7, 7.21), 0.98)
                box((0, 0.08, 15.29), (12.17, 9.64, 7.78), 0.79)
                wedge(octagon(16.74, 1.5, 10.26, 2.1), octagon(12.58, 1.96, 8.59, 1.4), 7.0, 13.34, 9.8, 0.43)
                box((0, 7.15, 9.23), (8.8, 1.5, 2.98), 0.33, (-17, 0, 0))
                for x in (-4.51, 4.51):
                    bolt((x, 6.33, 11.38), (0, 0.5, 1), 0.52)
                toe((-8.66, -2.35, 0), -51, 8.08, 12.62)
                toe((0.07, -6.8, 0), 0, 10.1, 15.11)
                toe((8.76, -2.02, 0), 49, 8.08, 12.64)
                bearing(-2.01, 12.1, -9.59, 9.63, 2.83)
                bearing(0.17, 17.58, -7.88, 7.88, 4.09)
                for end in (-1, 1):
                    x = end * 7.18
                    box((x, 0.17, 15.35), (2.62, 8.63, 10.09), 0.58)
                    cyl((end * 8.32, 0.17, 17.58), (end * 7.07, 0.17, 17.58), 2.6, 0.17, 24)
                    bolt((end * 8.26, 0.17, 17.58), (end, 0, 0), 0.84)
                    bolt((end * 9.4, -2.01, 12.1), (end, 0, 0), 0.76)
                    bolt((end * 8.381, 2.88, 13.4), (end, 0, 0), 0.61)
                    box((end * 6.13, -4.54, 11.93), (3.24, 2.8, 3.56), 0.38)
                    bolt((end * 6.13, -5.91, 12.19), (0, -1, 0), 0.64)


def base():
    part("Industrial tactical base")
    perimeter_steps = 192 if ULTRA else 144
    deck_radius = 56.15
    floor_z = 6.8
    disc = [
        (deck_radius * cos(tau * i / perimeter_steps), deck_radius * sin(tau * i / perimeter_steps))
        for i in range(perimeter_steps)
    ]

    def clip_polygon(points, boundary):
        for (ax, ay), (bx, by) in zip(boundary, boundary[1:] + boundary[:1]):
            if not points:
                break
            clipped = []
            px, py = points[-1]
            previous = (bx - ax) * (py - ay) - (by - ay) * (px - ax)
            for x, y in points:
                side = (bx - ax) * (y - ay) - (by - ay) * (x - ax)
                if (previous < 0) != (side < 0):
                    t = previous / (previous - side)
                    clipped.append((px + t * (x - px), py + t * (y - py)))
                if side >= 0:
                    clipped.append((x, y))
                px, py, previous = x, y, side
            points = clipped
        result = []
        for x, y in points:
            point = (round(x, 7), round(y, 7))
            if not result or point != result[-1]:
                result.append(point)
        if result and result[0] == result[-1]:
            result.pop()
        return result

    def section(x0, x1, y0, y1):
        return clip_polygon(disc, [(x0, y0), (x1, y0), (x1, y1), (x0, y1)])

    def shaped_plate(outline, layers):
        count = len(outline)
        cx = sum(x for x, y in outline) / count
        cy = sum(y for x, y in outline) / count
        verts = [(cx + (x - cx) * scale, cy + (y - cy) * scale, z) for z, scale in layers for x, y in outline]
        faces = [tuple(reversed(range(count))), tuple(range(len(verts) - count, len(verts)))]
        for start in range(0, len(verts) - count, count):
            for i in range(count):
                a, b = start + i, start + (i + 1) % count
                faces.append((a, b, b + count, a + count))
        raw(verts, faces)

    turn(
        (0, 0, 0),
        (0, 0, 1),
        [
            (0.0, 0),
            (0.0, 56.92),
            (0.30, 58.35),
            (0.79, 59.0),
            (1.43, 58.94),
            (4.29, 57.96),
            (4.88, 57.49),
            (4.88, 0),
        ],
        n=perimeter_steps,
    )
    turn(
        (0, 0, 0),
        (0, 0, 1),
        [
            (4.41, 55.06),
            (4.41, 57.63),
            (4.85, 57.69),
            (5.39, 57.21),
            (5.67, 57.17),
            (6.14, 56.94),
            (6.46, 56.58),
            (6.67, 56.20),
            (6.67, 55.61),
            (6.37, 55.43),
        ],
        n=perimeter_steps,
    )

    floor_layers = [(4.34, 1), (6.54, 1), (floor_z, 0.994)]
    for bounds in [
        (-60, 10.77, -60, -26.04),
        (-60, 10.77, -25.37, 22.63),
        (-60, 10.77, 23.29, 60),
        (11.54, 60, -25.32, 22.68),
        (11.54, 60, 23.32, 60),
    ]:
        shaped_plate(section(*bounds), floor_layers)

    for bounds in [
        (10.29, 12.06, -60, 60),
        (-60, 60, -26.46, -24.91),
        (-60, 60, 22.24, 23.75),
    ]:
        shaped_plate(section(*bounds), [(4.54, 1), (6.04, 0.996)])

    # Outline edges are shared by neighboring hexagons, including clipped rim cells.
    grate = section(11.56, 60, -60, -26.04)
    grate_verts, grate_faces = [], []
    shared, grate_edges = {}, {}

    def grate_vertex(point):
        vertex = shared.get(point)
        if vertex is None:
            vertex = len(grate_verts)
            shared[point] = vertex
            x, y = point
            grate_verts.extend(((x, y, 5.72), (x, y, 6.53)))
        return vertex

    def grate_skin(face):
        grate_faces.append(tuple(reversed(face)))
        grate_faces.append(tuple(i + 1 for i in face))

    def grate_wall(a, b):
        grate_faces.append((a, b, b + 1, a + 1))

    pitch = 2.98
    half_pitch = pitch / 2
    rise = half_pitch / sqrt(3)
    hex_corners = [(1, 1), (0, 2), (-1, 1), (-1, -1), (0, -2), (1, -1)]
    arc_steps = 8 if ULTRA else 6
    bore_steps = len(hex_corners) * arc_steps
    for row in range(floor(-deck_radius / (3 * rise)) - 1, ceil(-26.04 / (3 * rise)) + 2):
        for col in range(floor(11.56 / pitch) - 1, ceil(deck_radius / pitch) + 2):
            gx, gy = 2 * col + row % 2, 3 * row
            x, y = gx * half_pitch, gy * rise
            full_bore = x > 13.29 and y < -27.91 and hypot(x, y) < 54.2
            hexagon = [((gx + dx) * half_pitch, (gy + dy) * rise) for dx, dy in hex_corners]
            outline = clip_polygon(hexagon, [] if full_bore else grate)
            if len(outline) < 3:
                continue
            rim = [grate_vertex(point) for point in outline]
            for a, b in zip(rim, rim[1:] + rim[:1]):
                if (b, a) in grate_edges:
                    del grate_edges[b, a]
                else:
                    grate_edges[a, b] = None
            if not full_bore:
                grate_skin(rim)
                continue

            hole = [
                grate_vertex(
                    (x + 1.01 * cos(pi / 6 + tau * i / bore_steps), y + 1.01 * sin(pi / 6 + tau * i / bore_steps))
                )
                for i in range(bore_steps)
            ]
            midpoint = arc_steps // 2
            for edge, (a, b) in enumerate(zip(rim, rim[1:] + rim[:1])):
                start = edge * arc_steps
                grate_skin((a, b, hole[start + midpoint]))
                for step in range(arc_steps):
                    k = start + step
                    current, following = hole[k], hole[(k + 1) % bore_steps]
                    grate_skin((a if step < midpoint else b, following, current))
                    grate_wall(following, current)
    for a, b in grate_edges:
        grate_wall(a, b)
    raw(grate_verts, grate_faces)

    fasteners = []

    def deck_bolt(x, y, z=6.69, radius=0.48):
        fasteners.append((x, y))
        bolt((x, y, z), (0, 0, 1), radius)

    for i in range(24):
        angle = tau * (i + 0.43) / 24
        x, y = 53.8 * cos(angle), 53.8 * sin(angle)
        if not (x > 11.54 and y < -25.32) and abs(y - 22.96) > 1.5:
            deck_bolt(x, y)
    for y in (-48, -38, -30, -21, -11, 0, 11, 19, 27, 38, 48):
        deck_bolt(9.43, y)
        if y >= -21:
            deck_bolt(13.02, y)
    for y in (-48, -39, -30):
        deck_bolt(12.04, y, 6.45, 0.33)
    for x in (-41, -21, 0.5, 24, 41):
        deck_bolt(x, 21.22)
        deck_bolt(x, 24.86)
    for x in (-41, -21, 0.5, 23, 40):
        deck_bolt(x, -23.78)
        if x < 10:
            deck_bolt(x, -27.77)

    stud_outline = [
        (-1.59, -0.12),
        (-0.98, -0.40),
        (0.98, -0.40),
        (1.59, -0.12),
        (1.59, 0.12),
        (0.98, 0.40),
        (-0.98, 0.40),
        (-1.59, 0.12),
    ]
    stud_layers = (
        [(6.51, 0.93), (6.84, 1), (7.07, 0.93), (7.26, 0.71)] if ULTRA else [(6.51, 0.93), (6.87, 1), (7.25, 0.74)]
    )
    stud_verts, stud_faces = [], []
    sides = len(stud_outline)
    for row in range(-18, 19):
        for col in range(-16, 17):
            x = (col + 0.5 * (row % 2)) * 3.39
            y = row * 2.94
            if hypot(x, y) > 53.68 or (x > 10.76 and y < -25.30) or (15 < x < 34 and -25 < y < -18):
                continue
            if 15.48 < abs(x) < 49.52 and -20.52 < y < 15.52:
                continue
            if abs(x - 11.18) < 1.79 or min(abs(y - 22.99), abs(y + 25.71)) < 1.86:
                continue
            if (-38.4 < x < 6.5 and 26 < y < 39.6) or (-31.5 < x < -17.5 and -43 < y < -30.4):
                continue
            if any(hypot(x - bx, y - by) < 1.66 for bx, by in fasteners):
                continue
            angle = radians(42 if (row + col) % 2 else -42)
            c, s = cos(angle), sin(angle)
            start = len(stud_verts)
            stud_verts.extend(
                (x + (px * c - py * s) * scale, y + (px * s + py * c) * scale, z)
                for z, scale in stud_layers
                for px, py in stud_outline
            )
            end = len(stud_verts)
            stud_faces.extend((tuple(reversed(range(start, start + sides))), tuple(range(end - sides, end))))
            for layer in range(start, end - sides, sides):
                for i in range(sides):
                    a, b = layer + i, layer + (i + 1) % sides
                    stud_faces.append((a, b, b + sides, a + sides))
    raw(stud_verts, stud_faces)

    box((-1.5, 33.65, 6.81), (12.2, 10.75, 1.02), b=0.29)
    box((-1.5, 33.65, 7.30), (9.74, 8.19, 0.62), b=0.24)
    box((-1.5, 33.65, 7.58), (6.28, 4.93, 0.46), b=0.21)
    for x in (-6.5, 3.5):
        for y in (29.48, 37.82):
            bolt((x, y, 7.26), (0, 0, 1), 0.44)

    hose(
        [
            (-33.3, 31.4, 6.3),
            (-33.3, 31.4, 8.43),
            (-32.29, 31.4, 10.17),
            (-30.53, 31.4, 10.93),
            (-26.85, 31.4, 10.93),
            (-19.15, 31.4, 10.93),
            (-15.76, 31.4, 10.81),
            (-13.59, 31.4, 9.40),
            (-13.15, 31.4, 6.28),
        ],
        2.15,
        ribs=False,
    )
    for x in (-33.3, -13.15):
        turn(
            (x, 31.4, 6.44),
            (x, 31.4, 7.44),
            [
                (0, 0),
                (0, 2.93),
                (0.17, 3.22),
                (0.59, 3.22),
                (0.84, 2.84),
                (1.19, 2.58),
                (1.68, 2.47),
                (1.85, 2.29),
                (1.85, 0),
            ],
            n=36,
        )
        for i in range(4):
            angle = pi / 4 + i * pi / 2
            bolt((x + 2.8 * cos(angle), 31.4 + 2.8 * sin(angle), 7.0), (0, 0, 1), 0.34)
    for x in (-27.65, -19.54):
        ring((x - 0.62, 31.4, 10.93), (x + 0.62, 31.4, 10.93), 2.58, 1.83, b=0.16, n=32)
        ring((x - 0.34, 31.4, 10.93), (x + 0.33, 31.4, 10.93), 2.72, 2.31, b=0.10, n=32)

    casing = [
        (0, 0),
        (0, 0.92),
        (0.15, 1.14),
        (0.59, 1.21),
        (0.83, 1.08),
        (1.18, 1.08),
        (1.39, 1.21),
        (2.17, 1.21),
        (2.53, 1.17),
        (5.01, 1.13),
        (5.57, 1.02),
        (6.06, 0.94),
        (6.77, 0.94),
        (6.95, 0.85),
        (6.95, 0.65),
        (6.75, 0.57),
        (5.94, 0.57),
        (5.73, 0.39),
        (5.67, 0),
    ]
    for x, y, angle in [(-27.85, -38.72, -21), (-29.45, -35.07, 15), (16.93, -20.52, -10), (25.84, -20.8, -8)]:
        angle = radians(angle)
        turn((x, y, 7.82), (x + cos(angle), y + sin(angle), 7.82), casing, n=36)


def curved_patches(mesh, vertices, faces):
    """Fit quadratic triangle patches with one shared control point per curved edge."""
    corners = np.empty((len(mesh.loops), 3), np.float32)
    mesh.corner_normals.foreach_get("vector", corners.ravel())
    loops = np.empty_like(faces)
    mesh.loop_triangles.foreach_get("loops", loops.ravel())
    normals = corners[loops].astype(float)
    xyz = vertices[faces].astype(float)
    d = xyz[:, [1, 2, 0]] - xyz
    lengths = np.linalg.norm(d, axis=2)
    altitude = np.linalg.norm(np.cross(d[:, 0], d[:, 1]), axis=1) / np.maximum(1e-12, lengths.max(axis=1))

    # Tangent-plane estimates of the arc rise at each edge midpoint.
    next_n = normals[:, [1, 2, 0]]
    rise = np.sum((next_n - normals) * d, axis=2) / 8
    # Keep narrow fillets clear of adjacent flats and the mating faces.
    limit = np.minimum(0.08 * lengths, 0.074 * altitude[:, None])
    rise = np.clip(rise, -limit, limit)
    offset = ((normals + next_n) * (0.5 * rise[:, :, None])).reshape(-1, 3)
    a = faces.ravel()
    b = faces[:, [1, 2, 0]].ravel()
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    order = np.lexsort((lo, hi))
    start = np.r_[True, (lo[order[1:]] != lo[order[:-1]]) | (hi[order[1:]] != hi[order[:-1]])]
    ids = np.empty(len(order), np.int32)
    ids[order] = np.cumsum(start) - 1
    first = order[start]
    edges = np.stack((lo[first], hi[first]), axis=1)
    lift = np.zeros((len(edges), 3))
    np.add.at(lift, ids, offset * 0.5)
    # Bound displacement on both sides, including the thin side of a transition.
    width = np.minimum.reduceat(np.repeat(altitude, 3)[order], np.flatnonzero(start))
    size = np.linalg.norm(lift, axis=1)
    lift *= np.minimum(1, np.minimum(0.052, width * 0.058) / np.maximum(size, 1e-12))[:, None]
    lift[(vertices[edges, 2] == 0).all(axis=1)] = 0
    safe = width >= 0.006
    bend = safe & (np.linalg.norm(lift, axis=1) > 0.00036)
    ids = ids.reshape(-1, 3)
    curved = bend[ids].any(axis=1) & safe[ids].all(axis=1)
    split = np.zeros(len(edges), bool)
    split[ids[curved]] = True
    lift[~bend] = 0
    return vertices, faces, edges, ids, lift, curved, split


def refine(patch, target):
    """Sample curved patches on a barycentric lattice. Stitch their perimeters to flats."""
    v, f, edges, ids, lift, curved, split = patch
    flat = ~curved & ~split[ids].any(axis=1)
    border = ~(curved | flat)
    # Interior patches cost n² triangles. Transition fans cost n per split edge.
    count = int(curved.sum())
    sides = int(split[ids[border]].sum())
    fixed = int(flat.sum() + border.sum() * 3) - sides
    n = max(2, round((sqrt(sides * sides + 4 * count * max(0, target - fixed)) - sides) / (2 * count)))
    points = [v]
    triangles = [f[flat]]
    total = len(v)

    def append(xyz):
        nonlocal total
        points.append(xyz.astype(np.float32))
        idx = np.arange(total, total + len(xyz), dtype=np.uint32)
        total += len(xyz)
        return idx

    samples = np.zeros((len(edges), n - 1), np.uint32)
    a, b = v[edges[split]].astype(float).transpose(1, 0, 2)
    delta = lift[split]
    for k in range(1, n):
        t = k / n
        samples[split, k - 1] = append((1 - t) * a + t * b + 4 * t * (1 - t) * delta)

    def edge_points(mask, j):
        sequence = samples[ids[mask, j]]
        reverse = f[mask, j] > f[mask, (j + 1) % 3]
        sequence[reverse] = sequence[reverse, ::-1]
        return sequence

    # A boundary face gets only the fan required to avoid T junctions.
    center = append(v[f[border]].astype(float).mean(axis=1))
    for j in range(3):
        cut = split[ids[border, j]]
        p, q = f[border, j], f[border, (j + 1) % 3]
        triangles.append(np.column_stack((p[~cut], q[~cut], center[~cut])))
        row = np.column_stack((p[cut], edge_points(border, j)[cut], q[cut]))
        for k in range(n):
            triangles.append(np.column_stack((row[:, k], row[:, k + 1], center[cut])))

    grid = {(0, 0): f[curved, 0], (n, 0): f[curved, 1], (0, n): f[curved, 2]}
    ab, bc, ca = (edge_points(curved, j) for j in range(3))
    for i in range(1, n):
        grid[i, 0], grid[n - i, i], grid[0, n - i] = ab[:, i - 1], bc[:, i - 1], ca[:, i - 1]
    a, b, c = v[f[curved]].astype(float).transpose(1, 0, 2)
    l0, l1, l2 = lift[ids[curved]].transpose(1, 0, 2)
    for i in range(1, n):
        for j in range(1, n - i):
            x, y, z = (n - i - j) / n, i / n, j / n
            grid[i, j] = append(x * a + y * b + z * c + 4 * (x * y * l0 + y * z * l1 + z * x * l2))
    for i in range(n):
        for j in range(n - i):
            triangles.append(np.column_stack((grid[i, j], grid[i + 1, j], grid[i, j + 1])))
            if i + j < n - 1:
                triangles.append(np.column_stack((grid[i + 1, j], grid[i + 1, j + 1], grid[i, j + 1])))
    return np.ascontiguousarray(np.concatenate(points)), np.ascontiguousarray(np.concatenate(triangles))


def export_ultra(parts, start):
    # All vertex spans precede all index spans. Indices address the complete vertex buffer.
    meshes = []
    remaining = 20_000_000
    patches = sum(int(p[5].sum()) for p in parts.values())
    spans = []
    offset = 0
    for name, p in parts.items():
        weight = int(p[5].sum())
        v, t = refine(p, remaining * weight / patches)
        spans.append(dict(name=name, first_vertex=offset, vertices=len(v), triangles=len(t)))
        t += offset
        meshes.append((v, t))
        offset += len(v)
        patches -= weight
        remaining -= len(t)
        print(name, len(v), len(t), flush=True)
    file = HERE / "siege_dreadnought_20m.bin"
    with file.open("wb") as stream:
        for buffers in zip(*meshes):
            for data in buffers:
                stream.write(memoryview(data).cast("B"))
    meta = dict(
        vertices=offset,
        triangles=20_000_000 - remaining,
        parts=spans,
        layout="float32[vertices,3] then uint32[triangles,3], little endian, mm",
        build_s=time.perf_counter() - start,
    )
    file.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))


def main():
    start = time.perf_counter()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    torso()
    helmet()
    arms()
    reactor()
    legs()
    base()
    parts = {name: fuse(name, meshes) for name, meshes in groups.items()}
    if ULTRA:
        export_ultra(parts, start)
    else:
        export_3mf(parts)
    print("Elapsed", time.perf_counter() - start, flush=True)


if __name__ == "__main__":
    main()
