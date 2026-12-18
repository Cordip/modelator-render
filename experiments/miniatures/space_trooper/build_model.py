"""Sentry - Heavy Armored Space Trooper. Blender 5.3.1.

Run with Blender's --background --factory-startup --python build_model.py.
One coordinate unit is a millimetre. The model stands on Z=0 and faces -Y.
Profiles are constructed in local coordinates and posed before evaluation.
"""

from math import asin, cos, hypot, pi, radians, sin, tau
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import bpy
import bmesh
from mathutils import Vector, Matrix

ARMOR, TRIM, SUIT, PACK, RIFLE, BASE = range(6)
NAMES = (
    "Armor plates",
    "Pauldrons and trim",
    "Undersuit and joints",
    "Backpack power unit",
    "Heavy assault rifle",
    "Industrial tactical base",
)
parts = [[] for _ in NAMES]
frame = Matrix.Identity(4)
X, Y, Z = Vector((1, 0, 0)), Vector((0, 1, 0)), Vector((0, 0, 1))


def rotate(axis, degrees):
    return Matrix.Rotation(radians(degrees), 3, axis)


def place(origin, axes=None):
    return Matrix.Translation(Vector(origin)) @ (axes or Matrix.Identity(3)).to_4x4()


def mesh(part, name, vertices, faces, bevel=0, segments=3):
    """Orient the shell, round crease edges, then move into the assembly frame."""
    bm = bmesh.new()
    verts = [bm.verts.new(v) for v in vertices]
    for f in faces:
        bm.faces.new([verts[j] for j in f])
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    bm.normal_update()
    if bevel:
        edges = [e for e in bm.edges if e.calc_face_angle(0) > radians(25)]
        bmesh.ops.bevel(
            bm, geom=edges, offset=bevel, segments=segments, affect="EDGES", clamp_overlap=True, profile=0.5
        )
        bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=0.0001)
    if any(not e.is_manifold or not e.is_contiguous for e in bm.edges):
        raise ValueError(f"Open edge or inconsistent winding in {name}")
    bm.transform(frame)
    if bm.calc_volume(signed=True) < 0:
        bmesh.ops.reverse_faces(bm, faces=list(bm.faces))
    bm.verts.index_update()
    parts[part].append(
        (name, [tuple(v.co) for v in bm.verts], [tuple(v.index for v in f.verts) for f in bm.faces])
    )
    bm.free()


def loft(part, name, rings, bevel=0, segments=3, closed=False):
    """Bridge corresponding contours, capping both ends or closing the section."""
    n, m = len(rings[0]), len(rings)
    faces = []
    for i in range(m if closed else m - 1):
        a, b = i * n, (i + 1) % m * n
        for j in range(n):
            k = (j + 1) % n
            faces.append((a + j, a + k, b + k, b + j))
    if not closed:
        faces.extend([tuple(reversed(range(n))), tuple(range((m - 1) * n, m * n))])
    mesh(part, name, [v for ring in rings for v in ring], faces, bevel, segments)


def box(part, name, center, size, bevel=0.15, rot=None, segments=3):
    u, v, w = (s / 2 for s in size)
    t = place(center, rot)
    loft(
        part,
        name,
        [[t @ Vector((a, b, c)) for a, b in ((-u, -v), (u, -v), (u, v), (-u, v))] for c in (-w, w)],
        bevel,
        segments,
    )


def lathe(part, name, center, profile, n=48, rot=None, closed=False):
    t = place(center, rot)
    circle = [(cos(tau * i / n), sin(tau * i / n)) for i in range(n)]
    loft(part, name, [[t @ Vector((r * x, r * y, z)) for x, y in circle] for z, r in profile], closed=closed)


def octagon(w, d, k=0.36):
    return [
        (-w * (1 - k), -d),
        (w * (1 - k), -d),
        (w, -d * (1 - k)),
        (w, d * (1 - k)),
        (w * (1 - k), d),
        (-w * (1 - k), d),
        (-w, d * (1 - k)),
        (-w, -d * (1 - k)),
    ]


def plate(part, name, rows, bevel=0.3, shape=octagon):
    loft(part, name, [[(x + dx, y + dy, z) for dx, dy in shape(w, d)] for z, x, y, w, d in rows], bevel)


def badge(part, name, origin, polygon, steps, bevel=0.12, rot=None):
    """Escutcheon in the XZ plane, stepping forward along -Y."""
    t = place(origin, rot)
    loft(part, name, [[t @ Vector((x * s, -h, z * s)) for x, z in polygon] for h, s in steps], bevel)


def boss(part, center, r, depth, axis=-Y, n=32):
    lathe(
        part,
        "Countersunk stud",
        center,
        [(0, 0.86 * r), (0.13 * depth, r), (0.63 * depth, r), (0.9 * depth, 0.9 * r), (depth, 0.71 * r)],
        n,
        Z.rotation_difference(axis).to_matrix(),
    )


def pivot(part, center, r, axis=-Y):
    lathe(
        part,
        "Annular trunnion",
        center,
        [
            (h * r, s * r)
            for h, s in (
                (0, 0.87),
                (0.1, 1),
                (0.29, 1),
                (0.36, 0.95),
                (0.36, 0.82),
                (0.32, 0.78),
                (0.22, 0.78),
                (0.22, 0.73),
                (0.33, 0.73),
                (0.43, 0.64),
                (0.43, 0.54),
                (0.39, 0.46),
            )
        ],
        56,
        Z.rotation_difference(axis).to_matrix(),
    )


def hose(part, name, path, r, n=16):
    rings = []
    a = Vector(path[1]) - Vector(path[0])
    right = a.orthogonal().normalized()
    for i, p in enumerate(path):
        axis = (Vector(path[min(i + 1, len(path) - 1)]) - Vector(path[max(0, i - 1)])).normalized()
        up = axis.cross(right).normalized()
        right = up.cross(axis)
        radius = r(i) if callable(r) else r
        rings.append([Vector(p) + radius * (cos(tau * j / n) * right + sin(tau * j / n) * up) for j in range(n)])
    loft(part, name, rings)


def industrial_base():
    deck_z = 7.6
    floor_z = 6.5
    floor_radius = 32.3
    rim_segments = 288
    lathe(
        BASE,
        "Beveled pedestal and recessed deck",
        (0, 0, 0),
        [
            (0.00, 35.59),
            (0.10, 35.80),
            (0.26, 35.96),
            (0.43, 36.00),
            (0.67, 35.99),
            (5.83, 34.66),
            (6.22, 34.55),
            (6.47, 34.37),
            (6.62, 34.16),
            (6.77, 34.11),
            (7.21, 34.11),
            (7.44, 34.04),
            (deck_z, 33.87),
            (deck_z, 32.62),
            (7.47, 32.45),
            (7.29, floor_radius),
            (floor_z, floor_radius),
        ],
        n=rim_segments,
    )

    # Fit the seams and panel ends to the same circular polygon as the pedestal.
    panel_radius = floor_radius - 0.21
    deck_outline = [
        (panel_radius * cos(tau * i / rim_segments), panel_radius * sin(tau * i / rim_segments))
        for i in range(rim_segments)
    ]

    def clip(points, axis, line, sign):
        result = []
        for start, end in zip(points, points[1:] + points[:1]):
            a, b = sign * (start[axis] - line), sign * (end[axis] - line)
            if a >= 0:
                result.append(start)
            if a * b < 0:
                t = a / (a - b)
                result.append(tuple(s + t * (e - s) for s, e in zip(start, end)))
        return result

    def extrusion(name, outline, bottom, top, bevel):
        count = len(outline)
        vertices = [(x, y, z) for z in (bottom, top) for x, y in outline]
        faces = [tuple(range(count - 1, -1, -1)), tuple(range(count, 2 * count))]
        faces += [(i, (i + 1) % count, (i + 1) % count + count, i + count) for i in range(count)]
        mesh(BASE, name, vertices, faces, bevel=bevel, segments=3)

    def panel(name, xi, xf, yi, yf, z=deck_z, bevel=0.11):
        outline = deck_outline
        for axis, line, sign in ((0, xi, 1), (0, xf, -1), (1, yi, 1), (1, yf, -1)):
            outline = clip(outline, axis, line, sign)
        extrusion(name, outline, floor_z, z, bevel)

    panel("Center diamond plate", -6.28, 6.28, -14.75, 12.02)
    panel("Left standing plate", -34, -6.62, -14.75, 12.02)
    panel("Right standing plate", 6.62, 34, -14.75, 12.02)
    panel("Left forward quadrant", -34, -14.40, -34, -15.10)
    panel("Right forward quadrant", 14.40, 34, -34, -15.10)
    panel("Rear conduit deck", -34, 34, 12.36, 21.75)
    panel("Left rear access plate", -34, -10.18, 22.09, 34)
    panel("Center rear access plate", -9.83, 9.83, 22.09, 34)
    panel("Right rear access plate", 10.18, 34, 22.09, 34)

    panel("Grating aft mounting rail", -14.08, 14.08, -16.78, -15.10, 7.43)
    panel("Grating port mounting rail", -14.08, -13.27, -34, -17.03, 7.29)
    panel("Grating starboard mounting rail", 13.27, 14.08, -34, -17.03, 7.29)
    for i in range(-5, 6):
        x = i * 2.32
        panel(f"Grating bearing bar {i + 6:02d}", x - 0.61, x + 0.61, -34.0, -17.03, 7.31, 0.14)

    # Raised diamonds are confined to exposed areas of the standing plates.
    def tread(name, x, y, turn):
        angle = pi * (0.25 if turn else -0.25)
        c, s = cos(angle), sin(angle)
        outline = [
            (x + u * c - v * s, y + u * s + v * c) for u, v in ((-1.10, 0), (0, -0.31), (1.10, 0), (0, 0.31))
        ]
        extrusion(name, outline, deck_z, deck_z + 0.28, 0.073)

    for row in range(12):
        y = -12.85 + row * 2.03
        for col in range(5):
            x = -4.55 + col * 2.27
            tread(f"Center tread {row + 1:02d}.{col + 1}", x, y, (row + col) % 2)
    for side in (-1, 1):
        label = "Port" if side < 0 else "Starboard"
        for row in range(9):
            y = -6.6 + row * 1.77
            for col, x in enumerate((7.92, 30.31)):
                tread(f"{label} tread {row + 1:02d}.{col + 1}", side * x, y, (row + col) % 2)
        for row in range(4):
            y = -23.2 + row * 1.85
            for col in range(3):
                x = 16.3 + col * 2.3
                if hypot(x + 0.88, y - 0.88) < 31.7:
                    tread(f"{label} forward tread {row + 1}.{col + 1}", side * x, y, (row + col) % 2)
    for row in range(2):
        for col in range(7):
            tread(f"Rear access tread {row + 1}.{col + 1}", -6.6 + 2.2 * col, 26.65 + 1.95 * row, (row + col) % 2)

    def fastener(name, x, y, seat, radius, rotation):
        # A continuous bolt head with a recessed screwdriver slot.
        height = 0.45 * radius
        top_radius = 0.84 * radius
        slot = 0.25 * top_radius
        alpha = asin(slot / top_radius)
        cuts = (alpha, pi - alpha, pi + alpha, tau - alpha)
        angles = sorted([tau * i / 44 for i in range(44)] + list(cuts))
        count = len(angles)
        vertices, faces = [], []

        def vertex(angle, rr, zz):
            vertices.append((x + rr * cos(angle + rotation), y + rr * sin(angle + rotation), seat + zz))
            return len(vertices) - 1

        for rr, zz in ((0.83, 0), (0.96, 0.14), (1, 0.30), (0.97, 0.48)):
            for a in angles:
                vertex(a, rr * radius, zz * height)
        faces.append(tuple(reversed(range(count))))
        for layer in range(3):
            for i in range(count):
                j = (i + 1) % count
                faces.append(
                    (layer * count + i, layer * count + j, (layer + 1) * count + j, (layer + 1) * count + i)
                )

        high, low = {}, {}
        for i, a in enumerate(angles):
            if abs(sin(a)) >= slot / top_radius - 1e-8:
                high[i] = vertex(a, top_radius, height)
            if abs(sin(a)) <= slot / top_radius + 1e-8:
                low[i] = vertex(a, top_radius, 0.62 * height)
        for i, a in enumerate(angles):
            j = (i + 1) % count
            mid = (a + (angles[j] if j else tau)) / 2
            upper = low if abs(sin(mid)) < slot / top_radius else high
            faces.append((3 * count + i, 3 * count + j, upper[j], upper[i]))
        for a in cuts:
            i = angles.index(a)
            faces.append((3 * count + i, high[i], low[i]))
        for a, b in (cuts[:2], cuts[2:]):
            i, j = angles.index(a), angles.index(b)
            faces.append(tuple(high[k] for k in range(i, j + 1)))
            faces.append((high[i], high[j], low[j], low[i]))
        faces.append(tuple(low.values()))
        mesh(BASE, name, vertices, faces)

    for i in range(30):
        a = tau * (i + 0.5) / 30
        fastener(f"Rim screw {i + 1:02d}", 33.24 * cos(a), 33.24 * sin(a), deck_z, 0.44, a + pi / 6)
    for side in (-1, 1):
        label = "Port" if side < 0 else "Starboard"
        for i, (x, y) in enumerate(((12.9, -15.97), (8.7, -15.97), (4.4, -15.97))):
            fastener(f"{label} grating rail screw {i + 1}", side * x, y, 7.43, 0.47, side * pi / 4)
        for i, (x, y) in enumerate(
            (
                (15.48, -16.18),
                (23.3, -17.0),
                (15.55, -26.10),
                (27.15, -14.05),
                (7.69, -13.9),
                (7.69, 11.03),
                (26.45, 10.98),
                (26.0, 14.61),
                (17.95, 23.10),
                (11.24, 23.10),
                (8.58, 23.10),
                (4.22, 30.45),
            )
        ):
            fastener(f"{label} deck screw {i + 1:02d}", side * x, y, deck_z, 0.48, side * (0.22 + 0.73 * i))

    def conduit(name, xa, xb, y, radius):
        bend, lower_z = 1.36, 8.44
        upper_z = lower_z + bend
        sections = []
        socket = [
            (deck_z, 1.35),
            (7.70, 1.47),
            (7.86, 1.47),
            (7.99, 1.22),
            (8.10, 1.22),
            (8.20, 1.00),
            (lower_z, 1.00),
        ]
        for z, r in socket:
            sections.append((xa, z, 0, 1, r))
        for i in range(1, 17):
            a = pi * i / 32
            sections.append((xa + bend * (1 - cos(a)), lower_z + bend * sin(a), sin(a), cos(a), 1))

        coupling = [
            (0.23, 1),
            (0.34, 1.28),
            (0.46, 1.28),
            (0.51, 1.47),
            (0.59, 1.58),
            (0.82, 1.58),
            (0.90, 1.47),
            (0.95, 1.28),
            (1.11, 1.28),
            (1.22, 1.43),
            (1.36, 1.43),
            (1.47, 1),
        ]
        for x, r in [(xa + bend + d, r) for d, r in coupling] + [
            (xb - bend - d, r) for d, r in reversed(coupling)
        ]:
            sections.append((x, upper_z, 1, 0, r))

        for i in range(17):
            a = pi * i / 32
            sections.append((xb - bend * (1 - sin(a)), lower_z + bend * cos(a), cos(a), -sin(a), 1))
        for z, r in reversed(socket[:-1]):
            sections.append((xb, z, 0, -1, r))

        count = 40
        vertices = []
        for x, z, tx, tz, r in sections:
            for i in range(count):
                a = tau * i / count
                offset = radius * r * cos(a)
                vertices.append((x + tz * offset, y + radius * r * sin(a), z - tx * offset))
        last = len(vertices) - count
        faces = [tuple(reversed(range(count))), tuple(range(last, last + count))]
        for row in range(0, last, count):
            for i in range(count):
                j = (i + 1) % count
                faces.append((row + i, row + j, row + count + j, row + count + i))
        mesh(BASE, name, vertices, faces)

    conduit("Rear primary crossover conduit", -23.8, 23.8, 17.30, 0.79)
    conduit("Left secondary crossover conduit", -24.0, -6.08, 14.21, 0.66)
    conduit("Right secondary crossover conduit", 6.08, 24.0, 14.21, 0.66)


def backpack():
    def chamfered(width, height, corner):
        return [
            (-width + corner, -height),
            (width - corner, -height),
            (width, -height + corner),
            (width, height - corner),
            (width - corner, height),
            (-width + corner, height),
            (-width, height - corner),
            (-width, -height + corner),
        ]

    def rounded(outline, radius, steps=6):
        points = []
        for i, corner in enumerate(outline):
            previous = outline[i - 1]
            following = outline[(i + 1) % len(outline)]
            a = Vector(corner)
            b = a + (Vector(previous) - a).normalized() * radius
            c = a + (Vector(following) - a).normalized() * radius
            for step in range(steps + 1):
                t = step / steps
                p = (1 - t) ** 2 * b + 2 * t * (1 - t) * a + t**2 * c
                points.append(tuple(p))
        return points

    def louver(name, transform, left, right, level, floor, rise, height):
        flank = [(0.00, -0.5), (0.66, -0.27), (1.00, 0.06), (0.93, 0.39), (0.72, 0.50), (0.00, 0.31)]
        rings = []
        for position, scale in [(left, 0.74), (left + 0.23, 1.0), (right - 0.23, 1.0), (right, 0.74)]:
            rings.append(
                [transform(position, level + v * scale * height, floor + d * scale * rise) for d, v in flank]
            )
        loft(PACK, name, rings)

    def grille(name, transform, sections, levels, slat_width, slat_rise, slat_height):
        rings = []
        for depth, width, height, corner in sections:
            outline = rounded(chamfered(width, height, corner), min(0.28, corner * 0.4))
            rings.append([transform(u, v, depth) for u, v in outline])
        loft(PACK, name, rings)
        floor = sections[-1][0]
        for i, level in enumerate(levels):
            louver(
                f"{name} blade {i + 1}", transform, -slat_width, slat_width, level, floor, slat_rise, slat_height
            )

    rear_axis = Matrix.Rotation(-pi / 2, 3, "X")

    def screw(name, center, axis, radius):
        profile = [
            (0.0, 0.82),
            (0.08, 0.99),
            (0.18, 1.0),
            (0.36, 1.0),
            (0.47, 0.88),
            (0.47, 0.42),
            (0.33, 0.34),
            (0.27, 0.34),
        ]
        lathe(PACK, name, center, [(radius * z, radius * r) for z, r in profile], n=48, rot=axis)

    core = [
        (66.0, 4.34, 15.0, 23.8, 1.18),
        (66.45, 5.38, 14.4, 24.7, 1.30),
        (67.45, 6.72, 13.8, 25.71, 1.48),
        (69.9, 8.00, 13.8, 26.3, 1.60),
        (72.0, 8.55, 13.8, 26.3, 1.72),
        (75.7, 8.62, 13.8, 26.3, 1.72),
        (77.4, 8.95, 13.8, 26.3, 1.76),
        (79.6, 10.40, 13.8, 26.3, 1.92),
        (82.4, 11.20, 13.8, 26.3, 2.04),
        (92.2, 11.20, 13.8, 26.3, 2.04),
        (93.9, 12.72, 13.8, 26.3, 2.23),
        (94.7, 13.00, 13.8, 26.3, 2.30),
        (102.5, 13.00, 13.8, 26.3, 2.30),
        (104.15, 12.55, 14.08, 26.15, 2.30),
        (105.6, 11.63, 14.58, 25.66, 2.24),
        (106.3, 10.72, 14.99, 25.38, 2.1),
    ]
    core_rings = []
    for z, width, front, rear, corner in core:
        outline = rounded(chamfered(width, (rear - front) / 2, corner), 0.56, 9)
        core_rings.append([(x, y + (front + rear) / 2, z) for x, y in outline])
    loft(PACK, "Pack central cast housing", core_rings)

    mount = [
        (-5.0, -16.7),
        (5.0, -16.7),
        (8.18, -12.9),
        (8.2, 9.0),
        (9.5, 12.5),
        (8.12, 17.0),
        (-8.12, 17.0),
        (-9.5, 12.5),
        (-8.2, 9.0),
        (-8.18, -12.9),
    ]
    mount = rounded(mount, 0.45)
    loft(
        PACK,
        "Pack keyed mounting plate",
        [
            [(x * scale, depth, 85.3 + z * scale) for x, z in mount]
            for depth, scale in [(11.86, 0.92), (12.31, 1.0), (13.8, 1.0)]
        ],
    )

    grille(
        "Pack rear heat exchanger",
        lambda u, v, d: (u, d, 85.6 + v),
        [
            (26.3, 4.36, 10.54, 1.05),
            (26.63, 4.8, 10.35, 1.0),
            (27.18, 4.8, 10.12, 1.0),
            (27.5, 4.63, 9.98, 0.94),
            (27.5, 4.12, 9.48, 0.78),
            (26.61, 4.02, 9.30, 0.74),
        ],
        [i * 1.42 for i in range(-6, 7)],
        3.66,
        0.72,
        0.68,
    )

    grille(
        "Pack dorsal intake",
        lambda u, v, d: (v, 22.05 + u, d),
        [
            (106.3, 3.08, 5.87, 0.66),
            (106.7, 3.05, 5.87, 0.66),
            (108.0, 2.8, 5.58, 0.54),
            (108.0, 2.38, 5.04, 0.36),
            (106.62, 2.29, 4.86, 0.34),
        ],
        [i * 1.22 for i in range(-3, 4)],
        2.10,
        1.19,
        0.68,
    )

    for side, label in [(-1, "Left"), (1, "Right")]:
        grille(
            f"{label} pack service grille",
            lambda u, v, d: (side * d, 20.48 + u, 87.22 + v),
            [
                (11.2, 3.42, 4.3, 0.88),
                (11.67, 3.82, 4.35, 0.88),
                (13.60, 3.72, 4.19, 0.84),
                (14.07, 3.55, 4.02, 0.74),
                (14.07, 2.99, 3.48, 0.58),
                (12.50, 2.80, 3.24, 0.57),
            ],
            [i * 1.03 for i in range(-2, 3)],
            2.58,
            1.24,
            0.53,
        )

        pod_outline = rounded(
            [
                (-6.5, -2.6),
                (-5.25, -5.48),
                (-2.70, -7.12),
                (3.62, -6.52),
                (6.5, -3.64),
                (6.5, 2.18),
                (3.10, 7.12),
                (-3.82, 8.00),
                (-6.5, 4.68),
            ],
            0.65,
            12,
        )

        def pod_point(x, z, y, tilt):
            return (side * (19.5 + x), y + tilt * x, 99.5 + z)

        pod_profile = [
            (16.32, 0.64, 0.23, -0.24, -0.06),
            (14.45, 0.69, 0.23, -0.24, -0.06),
            (14.13, 0.735, 0.23, -0.24, -0.06),
            (14.13, 0.84, 0.18, -0.19, -0.06),
            (14.55, 0.89, 0.14, -0.13, -0.06),
            (15.36, 0.97, 0.05, -0.07, -0.04),
            (16.48, 1.0, 0.00, 0.00, 0.0),
            (23.82, 1.0, 0.00, 0.00, 0.0),
            (24.47, 0.972, 0.04, -0.04, 0.055),
            (25.30, 0.94, 0.11, -0.12, 0.11),
            (26.25, 0.84, 0.21, -0.29, 0.15),
            (26.61, 0.786, 0.22, -0.38, 0.16),
            (26.61, 0.69, 0.22, -0.38, 0.16),
            (26.29, 0.64, 0.22, -0.38, 0.16),
            (24.72, 0.60, 0.22, -0.38, 0.16),
        ]
        loft(
            PACK,
            f"{label} thruster formed cowl",
            [
                [pod_point(dx + scale * x, dz + scale * z, y, tilt) for x, z in pod_outline]
                for y, scale, dx, dz, tilt in pod_profile
            ],
        )

        for face, profile, direction in [("front", pod_profile[0], -1), ("rear", pod_profile[-1], 1)]:
            y, scale, dx, dz, tilt = profile
            throat = [(dx + scale * x, dz + scale * z) for x, z in pod_outline]
            for i in range(7):
                level = dz + (i - 3) * 1.17
                spans = []
                for boundary in (level - 0.32, level + 0.32):
                    intersections = [
                        x0 + (x1 - x0) * (boundary - z0) / (z1 - z0)
                        for j, (x1, z1) in enumerate(throat)
                        for x0, z0 in [throat[j - 1]]
                        if min(z0, z1) <= boundary < max(z0, z1)
                    ]
                    spans.append((min(intersections), max(intersections)))
                left = max(span[0] for span in spans) + 0.30
                right = min(span[1] for span in spans) - 0.30
                louver(
                    f"{label} thruster {face} vane {i + 1}",
                    lambda u, v, d: pod_point(u, v, y + direction * d, tilt),
                    left,
                    right,
                    level,
                    0,
                    1.34,
                    0.63,
                )

        rib_outline = rounded(
            [
                (-0.49, -10.0),
                (0.33, -10.0),
                (0.58, -8.3),
                (0.58, 8.6),
                (0.42, 10.0),
                (-0.37, 10.0),
                (-0.58, 8.38),
                (-0.58, -8.4),
            ],
            0.24,
        )
        loft(
            PACK,
            f"{label} pack longitudinal seam rib",
            [
                [(side * (5.74 + u * scale), depth, 91.3 + v * scale) for u, v in rib_outline]
                for depth, scale in [(26.3, 1.0), (26.51, 1.0), (27.11, 0.91)]
            ],
        )
        for z in (82.85, 88.25, 94.35, 99.8):
            screw(f"{label} pack seam fastener", (side * 5.74, 27.11, z), rear_axis, 0.45)

        for z in (93.3, 98.2, 101.18):
            screw(f"{label} pack flange fastener", (side * 8.63, 26.3, z), rear_axis, 0.49)

        # The return line is a single tube with shallow ferrules at each mounting foot.
        line_x = side * 5.72
        line = [(26.3, 74.52, 1.0, 0.0, 0.34), (26.43, 74.52, 1.0, 0.0, 0.36)]
        bend_radius = 0.54
        for i in range(13):
            angle = i * pi / 24
            line.append(
                (
                    26.46 + bend_radius * sin(angle),
                    74.52 + bend_radius * (1 - cos(angle)),
                    cos(angle),
                    sin(angle),
                    0.24,
                )
            )
        for z, radius in [
            (75.70, 0.24),
            (75.77, 0.30),
            (76.03, 0.30),
            (76.10, 0.24),
            (79.02, 0.24),
            (79.09, 0.30),
            (79.24, 0.30),
            (79.29, 0.24),
        ]:
            line.append((27.0, z, 0.0, 1.0, radius))
        for i in range(13):
            angle = i * pi / 24
            line.append(
                (26.46 + bend_radius * cos(angle), 79.36 + bend_radius * sin(angle), -sin(angle), cos(angle), 0.24)
            )
        line.extend([(26.43, 79.9, -1.0, 0.0, 0.36), (26.3, 79.9, -1.0, 0.0, 0.34)])
        loft(
            PACK,
            f"{label} pack coolant return",
            [
                [
                    (line_x + radius * cos(a), y - tz * radius * sin(a), z + ty * radius * sin(a))
                    for a in (2 * pi * i / 48 for i in range(48))
                ]
                for y, z, ty, tz, radius in line
            ],
        )

        box(
            PACK,
            f"{label} dorsal retaining cleat",
            (side * 7.53, 18.33, 106.78),
            (1.88, 2.06, 0.96),
            bevel=0.25,
            segments=5,
        )
        screw(f"{label} dorsal clamp stud", (side * 7.53, 18.33, 107.26), None, 0.48)

    drain = rounded(chamfered(3.84, 1.22, 0.72), 0.27)
    loft(
        PACK,
        "Pack tapered lower access cover",
        [
            [(x * scale, y, 72.12 + z * scale) for x, z in drain]
            for y, scale in [(26.3, 1.0), (26.51, 1.0), (27.24, 0.79), (27.43, 0.72)]
        ],
    )
    for x in (-2.32, 2.32):
        screw("Pack access cover screw", (x, 27.43, 72.12), rear_axis, 0.135)


def assault_rifle():
    bore = Matrix.Rotation(pi / 2, 3, "Y")

    def chamfered(u, v, width, height, cut):
        a, b = width / 2, height / 2
        return [
            (u - a + cut, v - b),
            (u + a - cut, v - b),
            (u + a, v - b + cut),
            (u + a, v + b - cut),
            (u + a - cut, v + b),
            (u - a + cut, v + b),
            (u - a, v + b - cut),
            (u - a, v - b + cut),
        ]

    def slab(name, outline, width, center=0, edge=0.15):
        loft(
            RIFLE, name, [[(x, y, z) for x, z in outline] for y in (center - width / 2, center + width / 2)], edge
        )

    def shell(name, outer, inner, slots, bevel=0.08):
        count = len(outer[0])
        stride = len(outer) * count
        faces = []
        for row in range(len(outer) - 1):
            for side in range(count):
                i = row * count + side
                j = row * count + (side + 1) % count
                if (row, side) in slots:
                    continue
                quad = (i, j, j + count, i + count)
                faces.append(quad)
                faces.append(tuple(stride + index for index in reversed(quad)))
        boundaries = {}
        for row, side in slots:
            i = row * count + side
            j = row * count + (side + 1) % count
            for a, b in ((i, j), (j, j + count), (j + count, i + count), (i + count, i)):
                if (b, a) in boundaries:
                    del boundaries[b, a]
                else:
                    boundaries[a, b] = None
        for i in (0, (len(outer) - 1) * count):
            for side in range(count):
                a = i + side
                b = i + (side + 1) % count
                boundaries[a, b] = None
        faces.extend((a, b, b + stride, a + stride) for a, b in boundaries)
        vertices = [point for ring in outer + inner for point in ring]
        if slots:
            used = sorted({index for face in faces for index in face})
            renumber = {index: new_index for new_index, index in enumerate(used)}
            vertices = [vertices[index] for index in used]
            faces = [tuple(renumber[index] for index in face) for face in faces]
        mesh(RIFLE, name, vertices, faces, bevel)

    def frame(name, outline, opening, width, center, edge=0.08):
        ends = (center - width / 2, center + width / 2)
        shell(
            name,
            [[(x, y, z) for x, z in outline] for y in ends],
            [[(x, y, z) for x, z in opening] for y in ends],
            set(),
            edge,
        )

    def spindle(name, profile, position=(0, 0, 0), steps=72, hollow=False):
        lathe(RIFLE, name, position, profile, steps, bore, closed=hollow)

    def screw(name, x, y, z, radius):
        sign = 1 if y > 0 else -1
        lathe(
            RIFLE,
            name,
            (x, y, z),
            [(0, radius * 0.9), (0.055, radius), (0.22, radius), (0.28, radius * 0.79)],
            48,
            Matrix.Rotation(-sign * pi / 2, 3, "X"),
        )
        box(
            RIFLE,
            name + " driver rib",
            (x, y + sign * 0.319, z),
            (radius * 1.15, 0.07, radius * 0.29),
            0.025,
            Matrix.Rotation(0.32, 3, "Y"),
        )

    slab(
        "Receiver",
        [
            (-12.5, -3.64),
            (-11.55, -4.85),
            (-5.85, -4.85),
            (-4.65, -6.5),
            (6.6, -6.5),
            (7.496, -4.55),
            (7.496, 4.65),
            (-9.8, 4.65),
            (-12.5, 2.85),
        ],
        6.72,
        edge=0.34,
    )
    slab(
        "Recoil plate",
        [(-12.5, -3.64), (-11.55, -4.85), (-9.92, -4.85), (-9.92, 3.92), (-12.5, 2.52)],
        0.42,
        -3.574,
        0.12,
    )
    for sign in (-1, 1):
        frame(
            "Ejection port surround",
            chamfered(-1.55, 0.4, 15.0, 5.7, 0.72),
            chamfered(0.25, 0.6, 6.75, 1.95, 0.34),
            0.34,
            sign * 3.534,
            0.10,
        )
        box(RIFLE, "Bolt visible in port", (0.52, sign * 3.444, 0.54), (4.38, 0.16, 1.08), 0.07)
        screw("Bolt release pivot", -7.52, sign * 3.708, 0.42, 1.05)
        screw("Front receiver screw", 4.42, sign * 3.708, 1.4, 0.45)
        screw("Rear lower receiver screw", -8.13, sign * 3.708, -1.65, 0.41)
        slab(
            "Magazine well cheek",
            [(-3.92, -3.77), (4.46, -3.77), (5.54, -4.65), (5.14, -6.23), (-3.00, -6.23)],
            0.31,
            sign * 3.519,
            0.10,
        )
        for z in (-4.57, -5.14, -5.71):
            box(RIFLE, "Magazine release serration", (-2.47, sign * 3.768, z), (1.3, 0.18, 0.24), 0.055)
        screw("Magazine catch pin", 4.2, sign * 3.678, -4.8, 0.40)
        screw("Recoil plate fastener", -11.2, sign * (3.788 if sign < 0 else 3.364), 0.12, 0.91)

    slab(
        "Pistol grip",
        [
            (-9.8, -4.854),
            (-6.34, -4.854),
            (-5.10, -6.68),
            (-6.35, -15.00),
            (-7.15, -15.65),
            (-10.75, -15.65),
            (-11.10, -15.00),
            (-9.05, -6.30),
        ],
        3.3,
        edge=0.32,
    )
    slab("Grip heel", [(-10.75, -15.654), (-7.15, -15.654), (-7.46, -16.22), (-10.5, -16.22)], 3.44, edge=0.12)
    for sign in (-1, 1):
        for i in range(3):
            box(
                RIFLE,
                "Grip heel checkering",
                (-8.58 - 0.12 * i, sign * 1.729, -13.6 - 0.51 * i),
                (2.12, 0.15, 0.24),
                0.05,
                Matrix.Rotation(-0.09, 3, "Y"),
            )
    frame(
        "Trigger guard",
        [(-5.0, -8.57), (-4.55, -9.05), (-1.78, -9.05), (-1.08, -8.32), (-0.91, -6.504), (-4.7, -6.504)],
        [(-4.27, -8.11), (-3.94, -8.49), (-2.14, -8.49), (-1.69, -8.05), (-1.47, -7.0), (-4.18, -7.0)],
        2.48,
        0,
        0.11,
    )
    slab(
        "Curved trigger",
        [(-3.93, -7.004), (-3.28, -7.004), (-3.13, -7.54), (-2.77, -7.99), (-3.07, -8.2), (-3.66, -7.79)],
        0.82,
        edge=0.09,
    )

    mag_x = 1.80
    mag_sections = [
        (-6.504, 0.82, 6.8, 4.37),
        (-7.47, 0.77, 6.8, 4.32),
        (-8.08, 0.73, 6.15, 3.88),
        (-10.37, 0.54, 6.06, 3.88),
        (-12.81, 0.21, 6.11, 3.88),
        (-15.04, -0.32, 6.25, 3.88),
        (-16.96, -1.06, 6.36, 3.88),
        (-17.52, -1.36, 6.36, 3.88),
    ]
    magazine = []
    for i, (z, cx, width, depth) in enumerate(mag_sections):
        ribs = []
        rise = (0.03, 0.03, 0.095, 0.33, 0.33, 0.33, 0.33, 0.085)[i]
        for x in (-1.57, 0, 1.57):
            ribs.extend([(x - 0.46, 0), (x - 0.29, rise), (x + 0.29, rise), (x + 0.46, 0)])
        side = [(-width / 2, -depth / 2 + 0.47), (-width / 2 + 0.47, -depth / 2)]
        side += [(x, -depth / 2 - h) for x, h in ribs]
        side.extend([(width / 2 - 0.47, -depth / 2), (width / 2, -depth / 2 + 0.47)])
        magazine.append([(x + mag_x + cx, y, z) for x, y in side + [(-a, -b) for a, b in side]])
    loft(RIFLE, "Fluted curved magazine", magazine, 0.06)
    loft(
        RIFLE,
        "Magazine floorplate",
        [
            [(x, y, z) for x, y in chamfered(cx + mag_x, 0, w, d, 0.56)]
            for z, cx, w, d in (
                (-17.524, -1.36, 6.66, 4.24),
                (-18.18, -1.53, 6.66, 4.24),
                (-18.46, -1.61, 6.27, 3.93),
            )
        ],
        0.095,
    )

    def guard_section(x, width, top, bottom, cut, skew):
        levels = (bottom + cut, -0.98, 1.87, top - cut)
        lean = (0, 0.78, -0.78, 0)
        negative_wall = [(x + d * skew, -width, z) for z, d in zip(levels, lean)]
        top_wall = [(x, -width + cut, top), (x, width - cut, top)]
        positive_wall = [(p, -y, z) for p, y, z in reversed(negative_wall)]
        bottom_wall = [(x, width - cut, bottom), (x, -width + cut, bottom)]
        return negative_wall + top_wall + positive_wall + bottom_wall

    guard_stations = [
        (7.5, 3.67, 0),
        (9.06, 3.70, 0),
        (15.95, 3.70, 1),
        (17.18, 3.70, 1),
        (20.48, 3.70, 1),
        (21.71, 3.70, 1),
        (25.01, 3.70, 1),
        (26.24, 3.70, 1),
        (29.54, 3.70, 1),
        (30.77, 3.70, 1),
        (33.75, 3.70, 0),
        (34.55, 3.48, 0),
    ]
    shell(
        "Ventilated handguard",
        [guard_section(x, w, 4.65, -4.55, 0.63, skew) for x, w, skew in guard_stations],
        [guard_section(x, w - 0.57, 4.08, -3.98, 0.36, skew) for x, w, skew in guard_stations],
        {(row, side) for row in (2, 4, 6, 8) for side in (1, 7)},
        0.12,
    )
    for sign in (-1, 1):
        slab(
            "Handguard lower reinforcement",
            [(8.85, -2.72), (31.7, -2.72), (32.64, -3.42), (31.73, -3.89), (9.42, -3.89)],
            0.31,
            sign * 3.859,
            0.10,
        )
        screw("Handguard crosspin", 10.37, sign * 3.704, 2.4, 0.68)
        screw("Handguard front crosspin", 32.48, sign * 3.704, 2.4, 0.53)
        screw("Handguard lower screw", 13.02, sign * 4.018, -3.34, 0.34)
        screw("Handguard lower screw", 29.82, sign * 4.018, -3.34, 0.34)
    box(RIFLE, "Forward lower accessory lug", (31.55, 0, -5.494), (5.0, 4.58, 1.88), 0.3)
    box(RIFLE, "Accessory lug foot", (32.4, 0, -6.798), (2.45, 3.25, 0.72), 0.16)

    spindle(
        "Barrel",
        [
            (7.5, 2.13),
            (11.4, 2.13),
            (12.27, 1.75),
            (30.7, 1.75),
            (31.42, 1.92),
            (34.55, 1.92),
            (35.32, 1.66),
            (36.136, 1.66),
        ],
    )
    spindle(
        "Muzzle shoulder",
        [(34.55, 1.93), (34.55, 2.55), (34.78, 2.77), (35.57, 2.77), (35.82, 2.52), (35.82, 1.67), (35.32, 1.67)],
        hollow=True,
    )
    spindle("Muzzle index ring", [(35.824, 1.665), (35.824, 1.93), (36.136, 1.93), (36.136, 1.665)], hollow=True)
    brake_stations = [(36.14, 2.24), (36.36, 2.49), (36.85, 2.49), (39.0, 2.49), (39.78, 2.49), (40.0, 2.24)]
    brake_outer, brake_inner = [], []
    port_edges = (8, 32, 56, 80)
    port_angles = 96
    for row, (position, radius) in enumerate(brake_stations):
        rings = [[], []]
        for index in range(port_angles):
            angle = pi * (index - 20) / 48
            distance = min(abs(index - edge) for edge in port_edges)
            port_rounding = max(0, 3 - distance) * 0.10
            offset = port_rounding if row == 2 else -port_rounding if row == 3 else 0
            for ring, r in zip(rings, (radius, 1.44)):
                ring.append((position + offset, r * cos(angle), r * sin(angle)))
        brake_outer.append(rings[0])
        brake_inner.append(rings[1])
    shell(
        "Ported muzzle brake",
        brake_outer,
        brake_inner,
        {(2, side) for side in (*range(8, 32), *range(56, 80))},
        0.105,
    )

    box(RIFLE, "Picatinny rail spine", (12.64, 0, 4.964), (42.12, 2.72, 0.62), 0.10)
    for index in range(30):
        x = -7.65 + index * 1.39
        loft(
            RIFLE,
            "Picatinny cross slot tooth",
            [
                [
                    (p, y, z)
                    for y, z in [
                        (-1.34, 5.278),
                        (1.34, 5.278),
                        (2.05, 5.61),
                        (1.88, 6.01),
                        (-1.88, 6.01),
                        (-2.05, 5.61),
                    ]
                ]
                for p in (x - 0.44, x + 0.44)
            ],
            0.065,
        )
    box(RIFLE, "Front sight base", (32.66, 0, 6.234), (1.16, 3.38, 0.44), 0.11)
    for sign in (-1, 1):
        box(
            RIFLE,
            "Front sight ear",
            (32.66, sign * 1.22, 6.794),
            (0.93, 0.69, 0.60),
            0.13,
            Matrix.Rotation(sign * 0.16, 3, "X"),
        )
    box(RIFLE, "Front sight blade", (32.66, 0, 6.778), (0.44, 0.43, 0.64), 0.09)

    box(RIFLE, "Optic rail clamp", (-0.12, 0, 6.264), (10.13, 4.67, 0.5), 0.13)
    box(RIFLE, "Armored optic housing", (-0.12, 0, 8.168), (9.38, 4.6, 3.3), 0.45, segments=4)
    for x, sign in ((-4.814, -1), (4.574, 1)):
        spindle(
            "Optic lens hood",
            [
                (0, 1.07),
                (0, 1.64),
                (sign * 0.62, 1.64),
                (sign * 0.81, 1.48),
                (sign * 0.81, 1.23),
                (sign * 0.65, 1.09),
            ],
            (x, 0, 8.19),
            80,
            True,
        )
        spindle(
            "Convex optic lens",
            [
                (0, 1.055),
                (sign * 0.25, 1.055),
                (sign * 0.43, 1.015),
                (sign * 0.53, 0.83),
                (sign * 0.58, 0.48),
                (sign * 0.61, 0.10),
            ],
            (x, 0, 8.19),
            80,
        )
    for sign in (-1, 1):
        screw("Optic adjustment turret", -0.12, sign * 2.304, 8.168, 1.25)
        for i in range(3):
            box(
                RIFLE,
                "Optic grip flute",
                (2.17 + 0.53 * i, sign * 2.394, 8.118),
                (0.26, 0.18, 1.05),
                0.055,
                Matrix.Rotation(-0.22, 3, "Y"),
            )
        screw("Optic clamp screw", -3.17, sign * 2.339, 6.264, 0.23)
    box(RIFLE, "Optic top battery cover", (-0.63, 0, 9.952), (3.35, 2.48, 0.26), 0.10)

    def hand_body(name, sections, plane, bevel=0.065):
        loft(
            SUIT,
            name,
            [
                [plane(position, u, v) for u, v in chamfered(center_u, center_v, width, height, cut)]
                for position, center_u, center_v, width, height, cut in sections
            ],
            bevel,
        )

    def digit(name, sections, across_finger):
        path = [Vector(point) for point, _, _ in sections]
        span = Vector(across_finger)
        rings = []
        for index, (_, width, depth) in enumerate(sections):
            tangent = (path[min(index + 1, len(path) - 1)] - path[max(index - 1, 0)]).normalized()
            normal = tangent.cross(span).normalized()
            rings.append(
                [
                    tuple(path[index] + span * u + normal * v)
                    for u, v in chamfered(0, 0, width, depth, min(width, depth) * 0.24)
                ]
            )
        loft(SUIT, name, rings, 0.035)

    hand_body(
        "Firing gauntlet armored palm",
        [
            (-13, -2.5, -8.7, 5.5, 5.5, 0.65),
            (-12.24, -2.69, -8.67, 5.9, 6.15, 0.7),
            (-11.27, -3.8625, -8.98, 3.685, 6.52, 0.7),
            (-9.40, -3.8625, -9.12, 3.685, 6.43, 0.58),
            (-8.32, -3.97, -9.62, 3.39, 6.27, 0.52),
        ],
        lambda p, y, z: (p, y, z),
    )
    hand_body(
        "Firing gauntlet backplate",
        [
            (-12.24, -5.824, -8.67, 0.36, 4.1, 0.14),
            (-11.27, -5.989, -8.98, 0.56, 4.68, 0.15),
            (-9.40, -5.959, -9.12, 0.5, 4.78, 0.15),
            (-8.32, -5.824, -9.62, 0.31, 3.74, 0.14),
        ],
        lambda p, y, z: (p, y, z),
        0.035,
    )
    for index, z in enumerate((-7.51, -9.13, -10.75, -12.37)):
        xf = -5.05 + (z + 6.68) * 0.15
        end_y = -1.69 if index < 2 else 0.44 - 0.16 * index
        loose_end = (
            [((xf + 1.68, -1.89, z), 1.30, 1.18), ((xf + 1.68, end_y, z), 1.14, 1.12)]
            if index < 2
            else [
                ((xf + 1.73, -1.51, z), 1.24, 1.19),
                ((xf + 1.60, end_y - 0.48, z), 1.42, 1.43),
                ((xf + 1.60, end_y, z), 1.14, 1.19),
            ]
        )
        digit(
            "Firing gauntlet segmented finger",
            [
                ((-8.316, -3.75, z), 1.39, 1.31),
                ((-7.63, -3.75, z), 1.52, 1.71),
                ((-7.08, -3.42, z), 1.45, 1.43),
                ((-6.89, -3.35, z), 1.28, 1.26),
                ((xf + 0.48, -3.12, z), 1.51, 1.62),
                ((xf + 1.32, -2.69, z), 1.49, 1.33),
                ((xf + 1.66, -2.19, z), 1.26, 1.13),
                *loose_end,
            ],
            (0, 0, 1),
        )
    digit(
        "Firing gauntlet folded thumb",
        [
            ((-10.69, -2.016, -7.69), 1.42, 1.12),
            ((-10.69, -1.57, -7.69), 1.70, 1.33),
            ((-10.88, -0.10, -7.58), 1.73, 1.65),
            ((-10.91, 0.27, -7.49), 1.53, 1.34),
            ((-10.90, 0.57, -7.45), 1.40, 1.29),
            ((-10.88, 1.23, -7.59), 1.57, 1.51),
            ((-10.87, 1.48, -7.78), 1.24, 1.16),
        ],
        (0, 0, 1),
    )

    hand_body(
        "Support gauntlet armored palm",
        [
            (6.596, 19.0, -7.2, 5.55, 5.55, 0.66),
            (5.73, 19.0, -7.38, 6.06, 5.48, 0.70),
            (4.46, 19.10, -7.78, 6.74, 4.88, 0.66),
            (3.31, 19.15, -7.74, 6.94, 4.76, 0.65),
            (1.55, 19.05, -7.72, 7.08, 4.88, 0.66),
            (-0.68, 18.94, -7.60, 7.25, 4.64, 0.54),
        ],
        lambda p, x, z: (x, p, z),
    )
    hand_body(
        "Support gauntlet backplate",
        [
            (5.73, 19.0, -10.294, 4.44, 0.34, 0.13),
            (4.46, 19.10, -10.484, 5.04, 0.52, 0.17),
            (3.31, 19.15, -10.374, 5.34, 0.50, 0.17),
            (1.55, 19.05, -10.414, 5.34, 0.50, 0.17),
            (-0.68, 18.94, -10.109, 5.08, 0.37, 0.15),
        ],
        lambda p, x, z: (x, p, z),
        0.035,
    )
    for x, tip in ((16.16, -5.17), (17.98, -4.90), (19.8, -4.77), (21.62, -5.02)):
        digit(
            "Support gauntlet segmented finger",
            [
                ((x, -0.684, -8.34), 1.57, 1.58),
                ((x, -1.11, -8.34), 1.69, 1.65),
                ((x, -1.46, -8.60), 1.72, 1.69),
                ((x, -2.35, -8.53), 1.65, 1.72),
                ((x, -2.65, -8.41), 1.48, 1.42),
                ((x, -2.91, -8.30), 1.43, 1.36),
                ((x, -4.05, -7.87), 1.71, 1.74),
                ((x, -4.67, -7.13), 1.69, 1.63),
                ((x, -4.79, -6.69), 1.51, 1.37),
                ((x, -4.86, -6.43), 1.49, 1.29),
                ((x, -4.91, tip - 0.26), 1.58, 1.5),
                ((x, -4.83, tip), 1.27, 1.20),
            ],
            (1, 0, 0),
        )
    hand_body(
        "Support gauntlet folded thumb",
        [
            (22.624, 3.97, -7.4, 1.15, 1.44, 0.23),
            (22.94, 4.15, -7.24, 1.50, 1.50, 0.33),
            (23.15, 4.61, -6.64, 1.55, 1.37, 0.30),
            (23.45, 4.95, -5.67, 1.42, 1.42, 0.30),
            (23.74, 5.12, -4.77, 1.52, 1.48, 0.31),
            (24.06, 5.09, -4.47, 1.12, 1.04, 0.23),
        ],
        lambda p, y, z: (p, y, z),
        0.035,
    )

    # Grooved palm pads seat against the underside of the shroud and the grip.
    for y in (-0.12, 0.49, 1.10):
        loft(
            SUIT,
            "Support palm ridge",
            [
                [
                    (x, y - 0.295, -5.276),
                    (x, y + 0.295, -5.276),
                    (x, y + 0.295, -4.81),
                    (x, y, -4.55),
                    (x, y - 0.295, -4.81),
                ]
                for x in (16.1, 22.0)
            ],
            0,
        )
    for z in (-10.9, -10.16, -9.42):
        loft(
            SUIT,
            "Grip pad",
            [
                [
                    (x, -2.015, z - 0.34),
                    (x, -2.015, z + 0.34),
                    (x, -1.89, z + 0.34),
                    (x, -1.65, z),
                    (x, -1.89, z - 0.34),
                ]
                for x in (-9.57, -8.72)
            ],
            0,
        )


def fillet_path(points, amount=0.42, steps=4):
    """Quadratic fillets, with the original endpoints retained for mating planes."""
    line = list(map(Vector, points))
    path = [line[0]]
    for a, b, c in zip(line, line[1:], line[2:]):
        p, q = b.lerp(a, amount), b.lerp(c, amount)
        for j in range(steps + 1):
            t = j / steps
            path.append(p.lerp(b, t).lerp(b.lerp(q, t), t))
    path.append(line[-1])
    return path


def contact(part, name, origin, r, h, axis=Z):
    # The V-shaped seat bears on its mating plane at the outer lip.
    lathe(
        part,
        name,
        origin,
        [(0, 0.87 * r), (0.14 * h, r), (0.69 * h, r), (h, r - 0.28), (h - 0.17, r - 0.54)],
        32,
        Z.rotation_difference(axis).to_matrix(),
    )


def helmet():
    global frame
    frame = place((0, -1.15, 0))
    # Forehead facets converge to a dropped, continuous V at the optical slit.
    contour = [
        (0, -9),
        (2.65, -9),
        (5.85, -7.2),
        (7.13, -5.35),
        (7.6, -2.8),
        (7.6, 2.4),
        (6.9, 5.25),
        (4.6, 7.36),
        (2.1, 8.1),
        (0, 8.1),
    ]
    contour = fillet_path(contour, 0.3, 3)
    contour += [(-x, y) for x, y in contour[-2:0:-1]]

    def section(z, w, d, shift=0, dip=0, inset=0):
        points = []
        for x, y in contour:
            mask = max(0, min(1, (-y - 4.9) / 2.2))
            points.append(
                (x * w - inset * 0.09 * x * mask, y * d + shift + inset * mask, z - dip * mask * (1 - abs(x) / 8))
            )
        return points

    rows = [
        (91.4, 0.65, 0.66, 0.48),
        (92.3, 0.81, 0.82, 0.22),
        (93.8, 0.89, 0.97, 0, 0.7),
        (96.9, 0.975, 1, 0, 1.3),
        (99.7, 1, 0.965, 0, 1.85),
        (99.87, 1, 0.964, 0, 1.85, 0.17),
        (99.98, 1, 0.964, 0, 1.85, 1.56),
        (100.3, 1, 0.964, 0, 1.85, 1.74),
        (101.48, 1, 0.99, 0, 1.85, 1.74),
        (101.77, 1, 0.99, 0, 1.85, 1.55),
        (101.94, 1.02, 1.045, 0, 1.85, 0.18),
        (102.13, 1.02, 1.045, 0, 1.85),
        (103.5, 1.015, 1.02, 0.04, 1.73),
        (105.7, 0.936, 0.955, 0.12, 1.3),
        (107.53, 0.81, 0.83, 0.21, 0.65),
        (108.82, 0.641, 0.68, 0.28, 0.22),
        (109.27, 0.536, 0.57, 0.37),
    ]
    dome = [section(*r) for r in rows[11:]]
    rings = [section(*r) for r in rows[:11]]
    rings.extend(zip(*(fillet_path(column, 0.48, 5) for column in zip(*dome))))
    loft(ARMOR, "Breacher helm", rings, 0.065, 3)
    loft(
        ARMOR,
        "Crown rail",
        [
            [(-w, y, z), (w, y, z), (w, y, h), (-w, y, h)]
            for y, z, h, w in [
                (-7.14, 108.05, 108.83, 2.37),
                (-5.4, 109.27, 110, 2.85),
                (5.33, 109.274, 110, 2.85),
                (6.42, 108.95, 109.45, 2.53),
            ]
        ],
        0.22,
        4,
    )
    # The projecting chin frame surrounds four deep breathing channels.
    chin = [(-2.41, -2.49), (2.41, -2.49), (2.1, 1.28), (1.38, 2.24), (-1.38, 2.24), (-2.1, 1.28)]
    badge(ARMOR, "Chin filter block", (0, -9.02, 95.18), chin, [(0, 1), (0.62, 0.95), (1.16, 0.85)], 0.115)
    for j in range(-2, 3):
        h = 3.42 - 0.29 * abs(j)
        box(ARMOR, "Grille fin", (j * 0.7, -10.51, 95.1), (0.36, 0.66, h), 0.09)
    for s in (-1, 1):
        pivot(ARMOR, (s * 7.757, -0.4, 100.8), 3.37, X * s)
        path = []
        for j in range(41):
            a = pi * 0.5 * j / 40
            path.append((s * (2.247 + 5.85 * sin(a)), -9.96 + 5.53 * (1 - cos(a)), 94.87 + 0.98 * j / 40))
        hose(ARMOR, "Cheek rebreather", path, lambda i: 0.82 if i % 4 in (0, 1) else 0.97)
    frame = Matrix.Identity(4)


def torso():
    # Pelvic shell with a chamfered fauld, cummerbund and paired kidney pouches.
    plate(
        SUIT,
        "Hip harness",
        [(52, 0, 0.45, 4.1, 6), (56.56, 0, 0.3, 5.27, 7.7), (56.56, 0, 0, 13.4, 8.7), (61.8, 0, 0, 12.25, 8.7)],
        0.46,
    )
    plate(
        SUIT,
        "Utility belt",
        [(61.8, 0, 0, 12.1, 8.75), (62.2, 0, 0, 13.43, 9.72), (65.42, 0, 0, 13.43, 9.7), (65.8, 0, 0, 12.1, 8.69)],
        0.2,
    )
    badge(
        ARMOR,
        "Codpiece",
        (0, -8.92, 56.9),
        [(-5, 3.85), (5, 3.85), (3, -3.22), (1.67, -4.4), (-1.67, -4.4), (-3, -3.22)],
        [(0, 1), (1.6, 0.89), (2.04, 0.7)],
        0.28,
    )
    for s in (-1, 1):
        for y in (1.39, 6.807):
            box(SUIT, "Ammo pouch", (s * 15.433, y, 61.81), (4, 5.41, 9.65), 0.61)
            box(SUIT, "Pouch flap", (s * 17.878, y, 63.31), (0.88, 5.03, 4.26), 0.34)
            box(SUIT, "Buckle strap", (s * 17.824, y, 59.15), (0.78, 2.52, 3.99), 0.19)
            boss(SUIT, (s * 18.319, y, 62.2), 0.63, 0.37, X * s)
    contact(SUIT, "Waist bearing", (0, 0, 72.34), 7.6, 0.19)
    contact(ARMOR, "Pelvic mount", (0, -8.92, 58.45), 1.69, 0.22, Y)
    for j in range(3):
        z = 65.8 + 2.18 * j
        plate(
            SUIT,
            "Abdominal bellows",
            [(z, 0, 0, 10.75, 8.4), (z + 0.7, 0, 0, 11.43, 9), (z + 2.18, 0, 0, 11.2, 8.82)],
            0.18,
        )
        for dx in (-3.4, 3.4):
            lathe(
                ARMOR,
                "Lamellar seat",
                (dx, -9.216, z + 0.89),
                [(0, 0.69), (0.216, 0.47), (0.01, 0.24)],
                28,
                rotate("X", -90),
            )
        badge(
            ARMOR,
            "Abdominal lamella",
            (0, -9.24, z + 1.07),
            [(-8.8, 0.95), (8.8, 0.95), (7.8, -0.52), (0, -1.03), (-7.8, -0.52)],
            [(0, 1), (1.83, 0.94)],
            0.19,
        )
    plate(
        ARMOR,
        "Cuirass",
        [
            (72.53, 0, 0, 11.57, 9.6),
            (74.12, 0, -0.16, 13.04, 10.7),
            (77.21, 0, -0.51, 13.2, 11.35),
            (82.87, 0, -0.51, 13.18, 11.35),
            (87.84, 0, 0, 12.65, 10.83),
        ],
        0.58,
    )
    # A separate, stepped breast plate wraps the lower edge of the gorget.
    breast = [
        (-9.45, 2.45),
        (-6.3, 3.61),
        (-3.2, 2.5),
        (3.2, 2.5),
        (6.3, 3.61),
        (9.45, 2.45),
        (9.05, -1.64),
        (0, -3.83),
        (-9.05, -1.64),
    ]
    badge(ARMOR, "Pectoral plate", (0, -11.87, 80.03), breast, [(0, 1), (0.74, 0.972), (1.5, 0.9)], 0.18)
    badge(
        ARMOR,
        "Sternum shield",
        (0, -13.373, 80.15),
        [(-3.25, 1.96), (3.25, 1.96), (2.82, -1.84), (0, -2.8), (-2.82, -1.84)],
        [(0, 1), (0.55, 0.89)],
        0.14,
    )
    for s in (-1, 1):
        for z in (79.8, 81.92):
            boss(ARMOR, (s * 7.27, -13.373, z), 0.4, 0.29)
        boss(ARMOR, (s * 2.08, -13.926, 81.21), 0.34, 0.27)
        path = []
        for j in range(61):
            a = j * pi / 120
            path.append((s * (7.7 + 4.36 * sin(a)), -12.69 + 6.84 * (1 - cos(a)), 83.98 + 7.01 * sin(a)))
        connector = Vector(path[0])
        v = (Vector(path[1]) - connector).normalized()
        lathe(
            ARMOR,
            "Feed ferrule",
            connector,
            [(0, 0.79), (-0.28, 0.93), (-0.62, 0.94), (-0.67, 0.88)],
            32,
            Z.rotation_difference(v).to_matrix(),
        )
        hose(ARMOR, "Ribbed collar feed", path, lambda i: 0.92 if i % 4 in (0, 1) else 1.13, 20)
    contact(ARMOR, "Reactor mount", (0, 10.845, 80), 3.7, 1.015, Y)
    # Flared gorget with a recessed inner wall and raised rear neck protection.
    profile = [
        (0, 8.29),
        (0, 11.43),
        (0.51, 11.93),
        (0.9, 11.93),
        (1, 11.69),
        (1, 10.38),
        (0.96, 10.19),
        (0.17, 10.19),
        (0.13, 8.29),
    ]

    def collar_ring(t, r):
        return [
            (r * cos(a), r * sin(a) - 0.36, 87.851 + t * (6.21 + 1.6 * sin(a)))
            for a in [tau * i / 88 for i in range(88)]
        ]

    loft(ARMOR, "Gorget", [collar_ring(*p) for p in profile], closed=True)
    contact(SUIT, "Cervical socket", (0, 0, 88.05), 5.31, 0.21, -Z)
    contact(SUIT, "Helmet mounting", (0, 0, 91.17), 4.47, 0.23)
    for j in range(4):
        z = 88.05 + j * 0.78
        lathe(SUIT, "Neck seal", (0, 0, z), [(0, 6.6), (0.2, 7.07), (0.53, 7.07), (0.78, 6.61)], 48)
    for j in range(-2, 3):
        angle = 6.6 * j
        t = rotate("Z", angle)
        box(ARMOR, "Collar vanes", t @ Vector((0, -12.61, 89.37)), (0.65, 0.62, 2.18), 0.13, t)


def leg(s):
    global frame
    frame = place((s * 18.6, -1.7, 0), rotate("Z", s * 10))
    # The cleats bear directly on the two standing plates.
    sole = lambda w, d: octagon(w, d, 0.265)
    plate(
        ARMOR,
        "Sabatons",
        [(7.86, 0, 0, 7.44, 10.95), (9.76, 0, 0, 7.44, 10.95), (10.13, 0, 0, 7.12, 10.72)],
        0.24,
        sole,
    )
    for y in (-7.45, -4, -0.55, 2.9, 6.35):
        loft(
            ARMOR,
            "Sole lug",
            [
                [
                    (x, y + dy, z)
                    for dy, z in [
                        (-1.32, 7.86),
                        (-0.86, 7.6),
                        (-0.36, 7.82),
                        (0.36, 7.82),
                        (0.86, 7.6),
                        (1.32, 7.86),
                    ]
                ]
                for x in (-5.85, 5.85)
            ],
        )
    plate(
        ARMOR,
        "Toe cap",
        [
            (10.13, 0, -0.02, 7.06, 10.68),
            (12.48, 0, 0.03, 6.85, 10.13),
            (13.81, 0, 0.21, 6.41, 9.52),
            (14.46, 0, 0.57, 5.91, 8.76),
        ],
        0.35,
        sole,
    )
    badge(
        ARMOR,
        "Toe bumper",
        (0, -10.957, 9.08),
        [
            (-4.3, -0.87),
            (4.3, -0.87),
            (3.8, 0.89),
            (2.18, 0.89),
            (1.82, 0.38),
            (-1.82, 0.38),
            (-2.18, 0.89),
            (-3.8, 0.89),
        ],
        [(0, 1), (0.72, 0.93)],
        0.13,
    )
    for side in (-1, 1):
        for j in range(4):
            box(ARMOR, "Side tread", (side * 7.65, -5.7 + 3.83 * j, 8.85), (0.42, 2.8, 1.42), 0.13)
    contact(TRIM, "Instep socket", (0, 1.3, 14.68), 5.6, 0.22, -Z)
    plate(
        TRIM,
        "Boot welt",
        [(14.68, 0, 1.33, 6.27, 8.32), (15.46, 0, 1.54, 6.34, 8.11), (16.15, 0, 1.61, 5.94, 7.62)],
        0.22,
    )
    frame = Matrix.Identity(4)

    # Flared ankle skirts flow into the recessed shin armor.
    def shin(z, w, d, drop=0):
        x = s * (18.39 - 0.202 * (z - 17))
        section = [(0, -1), (0.53, -0.94), (0.95, -0.57), (1, -0.28), (1, 0.42), (0.78, 0.8), (0.42, 0.95), (0, 1)]
        section += [(-a, b) for a, b in section[-2:0:-1]]
        return [(x + u * w, d * v, z - drop * abs(u)) for u, v in section]

    loft(TRIM, "Ankle edging", [shin(16.15, 7.95, 8.53), shin(17.37, 8.25, 8.91), shin(19.37, 8.23, 9.21)], 0.26)
    contact(TRIM, "Ankle seal", (s * 17.9, 0, 19.37), 6.85, 0.22)
    loft(
        ARMOR,
        "Greave",
        [shin(19.59, 8.1, 9.04), shin(23.86, 7.96, 8.83, 0.75), shin(30.58, 7.22, 7.75), shin(31.62, 6.83, 7.3)],
        0.36,
        4,
    )
    for z, dx, y in [(20.9, 2.98, -8.494), (28.68, 3.05, -7.61)]:
        for j in (-1, 1):
            boss(ARMOR, (s * (18.39 - 0.202 * (z - 17)) + j * dx, y - 0.17, z), 0.46, 0.39)
    # Align the ankle hinge with the rake of the greave.
    ankle_axis = Vector((s, 0, 0.235)).normalized()
    pivot(ARMOR, (s * 25.164, 0.08, 22.94), 3.14, ankle_axis)
    k = s * 14.64
    prof = [(0.21, 4.8), (0, 5.16), (0.23, 5.63)]
    for j in range(5):
        h = 0.23 + 1.53 * j
        prof.extend([(h + 0.21, 6.45), (h + 0.59, 6.64), (h + 1.1, 6.57), (h + 1.51, 5.85)])
    prof.extend([(8.1, 5.46), (7.88, 5.06)])
    lathe(SUIT, "Knee flexure", (k, 0, 31.62), prof)
    for side in (-1, 1):
        pivot(SUIT, (k + side * 6.643, 0, 35.63), 3.55, X * side)
    guard = [
        (-5.6, -3.6),
        (-6.51, 2.59),
        (-4.09, 5.69),
        (3.99, 5.69),
        (6.51, 2.59),
        (5.6, -3.6),
        (3, -5.54),
        (-3, -5.54),
    ]
    badge(TRIM, "Knee bezel", (k, -8.28, 36.03), guard, [(0, 0.89), (1.33, 1.075), (2.14, 1.04)], 0.29)
    badge(ARMOR, "Patella", (k, -10.64, 36.03), guard, [(0, 0.91), (2.04, 0.8), (3.28, 0.56)], 0.38)
    contact(TRIM, "Knee stud", (k, -10.42, 36.03), 4.1, 0.22, -Y)
    lathe(
        TRIM,
        "Knee seat",
        (k, -8.28, 36.03),
        [(0, 3.84), (1.14, 3.62), (1.31, 2.23), (1.64, 2.06), (1.31, 1.89)],
        48,
        rotate("X", -90),
    )
    for j in (-1, 1):
        boss(TRIM, (k + 6.16 * j, -10.42, 37.92), 0.32, 0.19)
    # Diverging cuisses with fluted front skirts and segmented hip seals.
    plate(
        ARMOR,
        "Thigh",
        [
            (39.72, 13.97 * s, 0.71, 6.82, 7.13),
            (41.68, 13.373 * s, 0.78, 7.39, 7.48),
            (47.25, 11.44 * s, 0.94, 7.96, 8.21),
            (51.64, 10.13 * s, 1.15, 7.34, 7.86),
        ],
        0.49,
    )
    contact(SUIT, "Hip socket", (11.25 * s, 1.36, 51.86), 4.72, 0.22, -Z)
    for j in range(4):
        z = 51.86 + j * 1.175
        lathe(SUIT, "Hip bellows", (s * 11.25, 1.36, z), [(0, 4.89), (0.26, 5.36), (0.9, 5.4), (1.175, 4.89)])
    t = rotate("Y", -s * 16)
    badge(
        ARMOR,
        "Thigh insert",
        (s * 12.03, -7.278, 46.84),
        [(-4.24, -3.69), (4.24, -3.69), (4.24, 2.5), (2.51, 3.64), (-4.24, 3.64)],
        [(0, 1), (0.92, 0.9)],
        0.22,
        t,
    )
    for j in (-1, 0, 1):
        box(
            ARMOR,
            "Thigh vent",
            Vector((12.03 * s, -8.45, 46.72)) + t @ Vector((0, 0, 1.5 * j)),
            (4.72, 0.5, 0.75),
            0.19,
            t,
        )
    # The side tasset is carried by a tapered saddle on the outside of the thigh.
    loft(
        ARMOR,
        "Tasset bracket",
        [
            [(s * x, y, z) for y, x in [(-2.2, a), (2.2, a), (2.2, b), (-2.2, b)]]
            for z, a, b in [(47.72, 19.208, 19.341), (50.56, 17.955, 18.742)]
        ],
        0.04,
    )
    badge(
        ARMOR,
        "Hip tasset",
        (s * 18.72, -0.22, 50.69),
        [(-5.62, 4), (5.62, 4), (6.13, -3.3), (3.7, -4.58), (-5.5, -4.58)],
        [(0, 1), (1.28, 0.96), (1.92, 0.8)],
        0.34,
        rotate("Z", s * 90) @ rotate("X", -12),
    )


def shoulder(s):
    # Sections across the shoulder follow a vault, dropping toward the outer edge.
    def vault(x, w, h, foot):
        yz = [
            (-0.85, 0),
            (-1, 0.11),
            (-1, 0.41),
            (-0.935, 0.61),
            (-0.747, 0.802),
            (-0.52, 0.937),
            (-0.254, 0.989),
            (0, 1),
        ]
        yz = fillet_path(yz, 0.465, 6)
        yz += [(-a, b) for a, b in yz[-2::-1]]
        return [(s * x, w * a, foot + (h - foot) * b) for a, b in yz]

    rows = [
        (15.65, 11.38, 96.78, 81.92),
        (18.25, 11.93, 96.18, 81.35),
        (23.3, 11.84, 94.68, 79.54),
        (27.1, 10.73, 92.53, 79.88),
        (30.63, 8.88, 83.62, 80.53),
    ]
    loft(TRIM, "Pauldron canopy", [vault(*r) for r in rows], 0.56, 5)
    loft(
        TRIM,
        "Pauldron inner arch",
        [vault(13.45, 12.07, 97.32, 82.04), vault(13.89, 12.72, 97.8, 81.64), vault(15.65, 12.63, 97.47, 81.79)],
        0.23,
        4,
    )
    loft(
        TRIM,
        "Skirt piping",
        [
            [
                (s * x, w * a, foot + z)
                for a, z in [
                    (-0.92, -1.59),
                    (-1, -1.19),
                    (-1, -0.28),
                    (-0.975, 0),
                    (0.975, 0),
                    (1, -0.28),
                    (1, -1.19),
                    (0.92, -1.59),
                ]
            ]
            for x, w, foot in [
                (15.65, 12.62, 81.79),
                (18.25, 12.72, 81.27),
                (23.3, 12.77, 79.526),
                (27.1, 11.74, 79.875),
                (31.42, 9.79, 80.53),
            ]
        ],
        0.16,
        4,
    )
    contact(TRIM, "Shoulder bridge", (13.446 * s, 0, 83.36), 1.04, 0.258, -X * s)
    for d in (-1, 1):
        lathe(
            TRIM,
            "Pivot base",
            (s * 17.9, d * 12.8, 84.64),
            [(0, 1.56), (0.866, 1.48)],
            32,
            Z.rotation_difference(-d * Y).to_matrix(),
        )
        pivot(TRIM, (s * 17, d * 12.8, 84.64), 3.29, Y * d)
        box(TRIM, "Lock bar", (s * 17, 14.286 * d, 84.64), (2.72, 0.37, 0.57), 0.11, rotate("Y", s * 49))
        for x, y, z in [(21, 11.894, 84.14), (25.65, 11.292, 83.54), (14.6, 12.658, 87.84)]:
            boss(TRIM, (x * s, y * d, z), 0.51, 0.35, Y * d)
    for j in range(3):
        a = (j - 1) * 0.52
        boss(
            TRIM,
            (14.56 * s, 12.08 * sin(a), 82.28 + 15.48 * cos(a) + 1.15 * abs(j - 1)),
            0.52,
            0.33,
            Vector((0, sin(a), cos(a))),
        )


def arm(s, gun):
    # Tapered cross sections roll from the grip plane to the elbow axis.
    left = s < 0
    start = gun @ Vector((-13, -2.5, -8.7) if left else (19, 6.6, -7.2))
    tangent = gun.to_3x3() @ (-X if left else Y)
    z0 = 70.23 if left else 67.23
    end = Vector((s * 25.33, -4.75, z0))

    def wrist_ring(t, r):
        ease = t * t * (3 - 2 * t)
        axis = tangent.lerp(Y, ease).normalized()
        a = axis.cross(Z).normalized()
        b = a.cross(axis).normalized()
        center = start.lerp(end, t) + t * (1 - t) * Vector((s * 7, -1, 0))
        return [center + r * (a * x + b * y) for x, y in octagon(1, 0.97, 0.55)]

    def sleeve(part, name, profile, b=0.22):
        loft(part, name, [wrist_ring(*p) for p in profile], b)

    def socket(t1, t2, radius):
        a, b = wrist_ring(t1, radius), wrist_ring(t2, radius)
        inside = wrist_ring(t1, radius - 0.47)
        lip = wrist_ring(t2, radius - 0.47)
        loft(SUIT, "Compression ring", [a, b, [p.lerp(q, 0.68) for p, q in zip(lip, inside)]])

    sleeve(SUIT, "Glove seal", [(0.00025, 2.56), (0.07, 3.34), (0.11, 3.77)], 0.12)
    socket(0.11, 0.134, 3.1)
    sleeve(TRIM, "Cuff", [(0.134, 4.21), (0.16, 4.84), (0.28, 5.21), (0.31, 4.93)])
    sleeve(TRIM, "Cuff liner", [(0.31, 3.66), (0.34, 3.66), (0.32, 3.2)], 0)
    # Raised ribs continue round both flanks of the vambrace heat sink.
    panels = []
    stations = [(0.34, 4.71, 0), (0.414, 4.94, 0), (0.446, 5.04, 0.39)]
    for j in range(5):
        t = 0.48 + j * 0.065
        stations.extend(
            [
                (t, 5.15 + j * 0.077, 0.39),
                (t + 0.014, 5.17 + j * 0.077, 0.12),
                (t + 0.042, 5.2 + j * 0.077, 0.12),
                (t + 0.054, 5.21 + j * 0.077, 0.39),
            ]
        )
    stations.extend([(0.818, 5.53, 0.39), (0.842, 5.34, 0), (0.966, 4.61, 0)])
    for t, r, rise in stations:
        ring = wrist_ring(t, r)
        row = []
        for i, p in enumerate(ring):
            row.append(p)
            if i in (2, 6):
                outward = (p - ring[(i + 5) % 8]).normalized()
                q = ring[i + 1]
                for u, v in ((0.1, 0), (0.19, 1), (0.81, 1), (0.9, 0)):
                    row.append(p.lerp(q, u) + rise * v * outward)
        panels.append(row)
    loft(ARMOR, "Vambrace", panels, 0.055, 3)
    socket(1, 0.966, 3.28)
    plate(
        SUIT,
        "Elbow sleeve",
        [
            (z0 - 4.9, s * 25.33, 0, 4.38, 4.37),
            (z0 - 3.54, s * 25.33, 0, 5.14, 4.75),
            (z0 + 3.46, s * 25.33, 0, 5.14, 4.75),
            (z0 + 4.9, s * 25.33, 0, 4.76, 4.75),
        ],
        0.7,
    )
    pivot(SUIT, (s * 30.47, -0.15, z0), 3.12, s * X)
    z = z0 + 4.9
    h = (77.67 - z) / 4
    rings = []
    for j in range(4):
        for u, r in [(0, 5.34), (0.26, 5.89), (0.71, 5.89)]:
            t = (u + j) / 4
            rings.append(
                [
                    (s * (25.33 - 2.21 * t) + r * cos(a * pi / 24), r * sin(a * pi / 24), z + (u + j) * h)
                    for a in range(48)
                ]
            )
    rings.append([(s * 23.12 + 5.3 * cos(a * pi / 24), 5.3 * sin(a * pi / 24), 77.67) for a in range(48)])
    loft(SUIT, "Bicep seal", rings)
    # A saddle follows the two slopes on the underside of the pauldron.
    loft(
        SUIT,
        "Deltoid saddle",
        [
            [
                (s * x, y, z)
                for y, z in [
                    (-3.55, 77.67),
                    (-3.55, h - 0.25),
                    (-3.25, h),
                    (-2.95, h - 0.22),
                    (2.95, h - 0.22),
                    (3.25, h),
                    (3.55, h - 0.25),
                    (3.55, 77.67),
                ]
            ]
            for x, h in [(19.65, 79.193), (23.3, 77.931), (26.78, 78.25)]
        ],
    )
    contact(SUIT, "Shoulder hinge", (13.5 * s, 0, 77.92), 1.51, 0.3, -s * X)
    for j in range(3):
        lathe(
            SUIT,
            "Deltoid coupling",
            (s * (13.5 + 1.29 * j), 0, 77.1),
            [(0, 1.93), (0.27, 2.31), (1.02, 2.31), (1.29, 1.93)],
            36,
            rotate("Y", s * 90),
        )


def export_3mf():
    target = Path(__file__).with_name("space_trooper.3mf")
    mime = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/></Types>'
    )
    rels = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Target="/3D/3dmodel.model" Id="rel0" '
        'Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>'
    )
    xml = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<model unit="millimeter" xml:lang="en-US" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">',
        '<metadata name="Title">Sentry - Heavy Armored Space Trooper</metadata><resources>',
    ]
    objects = []
    for name, pieces in zip(NAMES, parts):
        vertices, faces = [], []
        for _, v, f in pieces:
            offset = len(vertices)
            vertices.extend(v)
            faces.extend(tuple(offset + j for j in face) for face in f)
        data = bpy.data.meshes.new(name)
        data.from_pydata(vertices, [], faces)
        data.update()
        obj = bpy.data.objects.new(name, data)
        bpy.context.collection.objects.link(obj)
        objects.append(obj)
    deps = bpy.context.evaluated_depsgraph_get()
    for i, obj in enumerate(objects, 1):
        evaluated = obj.evaluated_get(deps)
        data = evaluated.to_mesh()
        data.calc_loop_triangles()
        vertices = [tuple(v.co) for v in data.vertices]
        faces = [tuple(f.vertices) for f in data.loop_triangles]
        print(obj.name, len(vertices), "vertices,", len(faces), "triangles")
        xml.append(f'<object id="{i}" type="model" name="{obj.name}"><mesh><vertices>')
        xml.extend('<vertex x="%.9g" y="%.9g" z="%.9g"/>' % v for v in vertices)
        xml.append("</vertices><triangles>")
        xml.extend('<triangle v1="%d" v2="%d" v3="%d"/>' % f for f in faces)
        xml.append("</triangles></mesh></object>")
        evaluated.to_mesh_clear()
    xml.append('<object id="7" name="Sentry" type="model"><components>')
    xml.extend(f'<component objectid="{i}"/>' for i in range(1, 7))
    xml.append('</components></object></resources><build><item objectid="7"/></build></model>')
    with ZipFile(target, "w", ZIP_DEFLATED, compresslevel=5) as archive:
        archive.writestr("[Content_Types].xml", mime)
        archive.writestr("_rels/.rels", rels)
        archive.writestr("3D/3dmodel.model", "\n".join(xml))


def build():
    global frame
    bpy.ops.wm.read_factory_settings(use_empty=True)
    for group in parts:
        group.clear()
    industrial_base()
    backpack()
    # Pose the weapon and both gauntlets together before routing the forearms.
    frame = place((0, -20.6, 71.5), rotate("Z", -19) @ rotate("Y", 17))
    gun = frame.copy()
    assault_rifle()
    frame = Matrix.Identity(4)
    for side in (-1, 1):
        leg(side)
        arm(side, gun)
        shoulder(side)
    torso()
    helmet()
    export_3mf()


if __name__ == "__main__":
    build()
