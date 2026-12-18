"""Build the five-part clamp with Blender in background mode. All output is in mm."""

from math import asin, atan2, cos, floor, hypot, inf, pi, radians, sin, sqrt, tan, tau
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import bmesh
import bpy

ROOT = Path(__file__).resolve().parent

SCALE = 2.65
Z0, Z1 = 30.5, 52.6


PITCH = 2.2
MAJOR_RADIUS = 5.5
MINOR_RADIUS = 4.45
BORE_HEIGHT = 7.5


def circle_angles(count):
    return [tau * index / count for index in range(count)]


def polar(z, radius, angle):
    return radius * cos(angle), radius * sin(angle), z


def fillet(z, radius, size, start, stop, steps=6):
    angles = (radians(start + (stop - start) * i / steps) for i in range(steps + 1))
    return [(z + size * sin(a), radius + size * cos(a)) for a in angles]


class Mesh:
    def __init__(self):
        self.verts = []
        self.faces = []

    def vertex(self, point):
        self.verts.append(point)
        return len(self.verts) - 1

    def ring(self, z, radius, angles):
        if radius == 0:
            return [self.vertex((0, 0, z))]
        return [self.vertex(polar(z, radius, angle)) for angle in angles]

    def bridge(self, first, second):
        count = max(len(first), len(second))
        for index in range(count):
            following = (index + 1) % count
            if len(first) == 1:
                face = first[0], second[following], second[index]
            elif len(second) == 1:
                face = first[index], first[following], second[0]
            else:
                face = first[index], first[following], second[following], second[index]
            self.faces.append(face)

    def lathe(self, profile, angles, edge=None):
        for z, radius in profile:
            ring = self.ring(z, radius, angles)
            if edge is not None:
                self.bridge(edge, ring)
            edge = ring
        return edge


def wrap_thread(mesh, columns, steps):
    for left, right in zip(columns, columns[1:]):
        bridge_thread(mesh, left, right, 0)
    # The helical seam advances by one complete turn.
    bridge_thread(mesh, columns[-1], columns[0], steps)


def bridge_thread(mesh, left, right, wrap):
    i = j = 0
    while i + 1 < len(left) and j + 1 < len(right):
        left_phase, left_next = left[i + 1]
        right_phase, right_next = right[j + 1]
        right_phase -= wrap
        first = left[i][1]
        second = right[j][1]
        if left_phase == right_phase:
            mesh.faces.append((first, second, right_next, left_next))
            i += 1
            j += 1
        elif left_phase < right_phase:
            mesh.faces.append((first, second, left_next))
            i += 1
        else:
            mesh.faces.append((first, second, right_next))
            j += 1


def mesh_object(name, verts, faces):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def finish(obj):
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    assert all(e.is_contiguous for e in bm.edges) and all(v.is_manifold for v in bm.verts), obj.name
    assert bm.calc_volume(signed=True) > 0, obj.name
    bm.to_mesh(obj.data)
    bm.free()


# The casting cage is dimensioned in front-elevation drawing coordinates, with
# half-depth measured from the parting plane. Each strip shares its edge loops.
def mix(a, b, t):
    return tuple(x + t * (y - x) for x, y in zip(a, b))


def normal(a, b):
    x, y = a[1] - b[1], b[0] - a[0]
    length = hypot(x, y)
    return x / length, y / length


def round_edge(point, n, width):
    x, y = point
    return [
        (x + s * n[0], y + s * n[1], d)
        for s, d in [(0, 0), (0, width - 4), (0, width - 1), (1, width), (4, width)]
    ]


def casting():
    verts, faces = [], []

    def strip(a, b, closed=False):
        assert len(a) == len(b)
        start = len(verts)
        verts.extend(a + b)
        count = len(a)
        for i in range(-int(closed), count - 1):
            p, q = start + i % count, start + i + 1
            faces.append((p, q, q + count, p + count))

    def loft(rows, closed=False):
        for a, b in zip(rows, rows[1:]):
            strip(a, b, closed)

    # Control stations shared by the outside bead and the broad throat flange.
    # fmt: off
    outer = [
        [(194,102), (211,92), (235,81), (263,73), (292,70), (318,72), (338,80), (355,93)],
        [(355,93), (367,106), (376,120), (382,137), (384,154), (384,176),
         (384,235), (384,294), (384,315), (381,333), (375,350), (365,365), (354,376)],
        [(354,376), (338,388), (319,396), (297,399), (278,398), (255,392),
         (235,385), (223,383)],
    ]
    inner = [
        [(234,142), (246,142), (260,142), (276,142), (287,142), (295,142), (302,144), (307,149)],
        [(307,149), (311,154), (313,161), (313,172), (313,189), (313,234),
         (313,279), (313,302), (313,311), (311,319), (306,325)],
        [(306,325), (300,330), (293,332), (282,332), (264,332), (247,332),
         (233,332.1), (223,332.5)],
    ]

    # fmt: on
    def beads(sections, width, direction):
        path = [sections[0][0]] + [p for section in sections for p in section[1:]]
        rows = []
        for i, p in enumerate(path):
            n = normal(path[max(0, i - 1)], path[min(len(path) - 1, i + 1)])
            if i == len(path) - 1:
                n = (0, -1)
            rows.append(round_edge(p, tuple(v * direction for v in n), width))
        loft(rows)
        borders = []
        i = 0
        for section in sections:
            borders.append([row[-1] for row in rows[i : i + len(section)]])
            i += len(section) - 1
        return rows[0], rows[-1], borders

    crown, heel, out = beads(outer, 13, 1)
    throat, toe, inside = beads(inner, 24, -1)
    # fmt: off
    jaw_web = [(189,112,13.3), (188,121,14.7), (194,128,17), (207,133,21.5)]
    boss_web = [(222,378,13), (219,376,13), (216,374,13.5), (214,370,14.5), (213,364,15.5),
                (212,356,17), (212,349,19), (214,344,22), (217,340,23.5)]
    bars = [jaw_web, [(350,105,13.3), (340,114,15.5), (330,124,18.5), (318,136,22)],
            [(349,364,13.3), (339,356,15.5), (329,346,18.5), (317,334,22)], boss_web]

    # fmt: on
    # Each recess has a rolled lip, a drafted wall and a separate inside radius.
    def pocket(section, top, end, bottom, start):
        border = out[section] + bars[section + 1] + inside[section][::-1] + bars[section][::-1]
        rim = top + end + bottom[::-1] + start[::-1]
        assert len(border) == len(rim)
        loft_rows = [border]
        inset = []
        for i, p in enumerate(rim):
            a = normal(rim[i - 1], p)
            b = normal(p, rim[(i + 1) % len(rim)])
            k = 1 + a[0] * b[0] + a[1] * b[1]
            inset.append(((a[0] + b[0]) / k, (a[1] + b[1]) / k))
        for s, fall in [(0, 0), (1.3, 0), (2.35, 0.14), (3.4, 0.77), (4.9, 1), (6.2, 1)]:
            loft_rows.append(
                [
                    (x + s * dx, y + s * dy, d + (7 - d) * fall)
                    for (x, y, d), (dx, dy) in zip(rim, inset)
                ]
            )
        loft(loft_rows, True)

    # fmt: off
    pocket(0,
        [(202,109,13), (215,102,13), (239,91,13), (264,84,13), (291,82,13),
         (313,84,13), (327,89,13), (334,95,13)],
        [(336,101,13), (333,109,14), (326,117,15), (317,126,17)],
        [(218,130,19), (236,130,19), (259,130,19), (278,130,19), (291,130,19),
         (298,131,19), (304,132,19), (310,131,18)],
        [(199,114,13), (199,121,15), (202,127,17), (208,130,19)])
    pocket(1,
        [(350,117,13), (358,117,13), (365,124,13), (370,137,13), (372,153,13),
         (372,176,13), (372,235,13), (372,295,13), (372,315,13), (369,331,13),
         (364,345,13), (357,352,13), (349,352,13)],
        [(343,350,13), (336,344,14), (329,337,16), (325,331,18)],
        [(324,146,19), (325,153,19), (325,162,19), (325,175,19), (325,195,19),
         (325,235,19), (325,280,19), (325,301,19), (325,311,19), (324,319,19), (323,325,19)],
        [(343,120,13), (336,126,14), (329,133,16), (325,139,18)])
    pocket(2,
        [(334,374,13), (327,381,13), (312,386,13), (296,387,13),
         (278,386,13), (256,380,13), (238,375,13), (229,374,13)],
        [(225,373.5,13), (222,372.5,13.5), (219,370.5,14), (217,367,14.5), (216,362,15),
         (216,356,16), (216.5,351,17.5), (219,347,18.5), (223,344.5,19)],
        [(310,340,18), (302,342,19), (294,344,19), (282,344,19),
         (263,344,19), (246,344,19), (234,344,19), (228,344,19)],
        [(336,368,13), (333,361,14), (326,353,15), (318,345,17)])

    # fmt: on
    # Wrap the jaw's D-shaped sole up and over the ledge into the crown.
    # fmt: off
    sole = [(150,0), (150,10), (155,20), (164,28), (176,31), (187,31), (199,31),
            (206,31), (212,30), (217,27), (219,23), (219,19), (219,10), (219,0)]

    # fmt: on
    def jaw_ring(level, shrink):
        return [
            (185 + (x - 185) * (1 - shrink / 34), level, d * (1 - shrink / 31)) for x, d in sole
        ]

    base = jaw_ring(151, 3)
    faces.append(tuple(range(len(verts), len(verts) + len(base))))
    verts.extend(base)
    # fmt: off
    ledge = [(150,133,0), (150,133,10), (155,133,20), (164,133,28), (176,133,31),
             (187,133,31), (199,133,31), (207,133,31), (213,133,30), (217,136,27.5),
             (219,141,23), (219,143.5,18), (219,144,10), (219,144,0)]
    loft([base, jaw_ring(151, 0.9), jaw_ring(150,0), jaw_ring(148,0), jaw_ring(146,0),
          mix_ring(jaw_ring(146,0), ledge, 0.8), ledge,
          [(153,133,0), (153,133,9), (158,133,18), (166,133,25), (176,133,28),
           (187,133,28), (199,133,28), (207,133,28), (213,133.5,28), (218,135,26.8),
           (220,139,24.5), (221,142,21), (221,142,12), (221,142,0)],
          [(156,133,0), (156,133,8), (160,133,14), (167,133,19), (174,133,21),
           (184,133,22), (195,133,24), (205,133,25.5), (213,133,26), (220,135,25.6),
           (223,139,24.3), (224,142,22), (224,142,15), (224,142,0)],
          [(160,131,0), (160,131,8), (163,131,13), (167,131,16), (172,131,17),
           (180,131,18), (189,131,20), (201,131.5,22), (212,132,24), (222,135,24.5),
           (226,140,24), (227,142,23), (227,142,18), (227,142,0)],
          [(168,123,0), (168,123,8), (170,123,12), (173,124,14), (176,124,14),
           (181,125,15), (188,128,17), (197,130,20), (209,132,22), (225,136,24),
           (230,141,24), (230,142,23), (230,142,19), (230,142,0)],
          crown + jaw_web + throat[::-1]])

    # fmt: on
    # Leave an aperture in the barrel. Two curved return loops carry the
    # asymmetric flange widths around its wall before the arm becomes straight.
    vtop, vbottom = 468 - Z1 * SCALE, 468 - Z0 * SCALE
    radius = 10.85 * SCALE

    def arc(y, angle, r=radius, cap=False):
        angles = [angle + (180 - angle) * i / 12 for i in range(13)]
        if cap:
            angles = [angle * i / 6 for i in range(6)] + angles
        return [(185 + r * cos(radians(a)), y, r * sin(radians(a))) for a in angles]

    opening = [
        (vbottom - 1.6, 63),
        (381, 63),
        (371, 63),
        (361, 63),
        (350, 65),
        (337, 70),
        (vtop + 1.6, 70),
    ]
    # Six spans across either end of the opening and six up its side.
    barrel = [arc(y, angle) for y, angle in opening]
    loft(barrel)
    ends = []
    for (y, angle), level, s in [(opening[0], vbottom, -1), (opening[-1], vtop, 1)]:
        end = arc(y, angle, cap=True)
        loft(
            [
                end,
                arc(level + s * 0.7, angle, radius, True),
                arc(level, angle, radius - 1, True),
                arc(level, angle, radius - 2.5, True),
                arc(level, angle, radius - 4, True),
            ]
        )
        ends.append(end[:7])
    aperture = ends[0] + [row[0] for row in barrel[1:-1]] + ends[1][::-1]
    # fmt: off
    transition = [
        (217,382.4,0), (217,382.4,6), (216,382.3,10), (215,382,13), (214,381,15),
        (212,379,16.5), (210,376,17.5), (209,371,18), (208.5,364,18.5), (207,356,20),
        (205,347,22.7), (202,340,25), (201,337,26), (204,335,25.6),
        (208,333,25), (212,332.8,23), (215,332.8,19), (217,332.8,11), (217,332.8,0)]
    # fmt: on
    exit_row = heel + boss_web + toe[::-1]
    roll = [(x + 0.4, y - 2, d) for x, y, d in aperture[:5]]
    roll += [(x + 3.0, y, d - 1.45) for x, y, d in aperture[5:-5]]
    roll += [(x + 0.4, y + 2, d) for x, y, d in aperture[-5:]]
    loft([aperture, roll, transition, exit_row])

    obj = mesh_object(
        "Cast frame",
        [((x - 185) / SCALE, d / SCALE, (468 - y) / SCALE) for x, y, d in verts],
        faces,
    )
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.mirror(
        bm, geom=list(bm.verts) + list(bm.edges) + list(bm.faces), axis="Y", merge_dist=0.0001
    )
    bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=0.0001)
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    bm.to_mesh(obj.data)
    bm.free()
    mod = obj.modifiers.new("Cast radii", "SUBSURF")
    mod.levels = 3
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.modifier_apply(modifier=mod.name)
    # Reduce the casting before adding the precision helical surfaces.
    reduce = obj.modifiers.new("Preserve radii on the casting", "DECIMATE")
    reduce.ratio = 0.345
    reduce.use_collapse_triangulate = True
    bpy.ops.object.modifier_apply(modifier=reduce.name)
    close_casting(obj)
    return obj


def mix_ring(row, other, t):
    return [mix(a, b, t) for a, b in zip(row, other)]


def close_casting(obj):
    """Cap flat webs after subdivision, leaving the boss open for machining."""
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    ends = {}
    floors = []
    for edge in bm.edges:
        if not edge.is_boundary:
            continue
        z = edge.verts[0].co.z
        if abs(z - Z0) < 0.001 or abs(z - Z1) < 0.001:
            ends.setdefault(round(z, 1), []).append(edge)
        else:
            floors.append(edge)
    for sign in (-1, 1):
        side = [e for e in floors if sign * e.verts[0].co.y > 0]
        bmesh.ops.triangle_fill(bm, edges=side, use_beauty=True)
    for vertex in bm.verts:
        if vertex.is_boundary and abs(vertex.co.z - Z0) > 0.001 and abs(vertex.co.z - Z1) > 0.001:
            raise RuntimeError(f"Open edge at {vertex.co}")
    bore(bm, ends)
    bm.to_mesh(obj.data)
    bm.free()


def bore(bm, land):
    """Thread the casting at the spindle phase, with conical lead-ins at both ends."""
    mesh = Mesh()
    angles = circle_angles(112)
    rings, mouths = {}, {}
    for z, sign in [(Z0, 1), (Z1, -1)]:
        last = None
        for offset, radius in [(0, 6.45), (0.08, 6.31)]:
            row = mesh.ring(z + sign * offset, radius, angles)
            if last:
                mesh.bridge(last, row)
            else:
                mouths[z] = row
            last = row
        rings[z] = last
    profile = [(-0.845, 4.64), (-0.56, 5.69), (0.56, 5.69), (0.845, 4.64)]
    columns = []
    for i, a in enumerate(angles):
        col = [(-inf, rings[Z0][i])]
        for turn in range(floor(Z0 / PITCH) - 1, floor(Z1 / PITCH) + 2):
            for j, (offset, r) in enumerate(profile):
                z = (turn + i / len(angles)) * PITCH + offset
                if Z0 + 0.085 < z < Z1 - 0.085:
                    radius = max(r, 6.39 - min(z - Z0, Z1 - z))
                    col.append((turn * len(profile) + j, mesh.vertex(polar(z, radius, a))))
        col.append((inf, rings[Z1][i]))
        columns.append(col)
    wrap_thread(mesh, columns, len(profile))
    vertices = [bm.verts.new(p) for p in mesh.verts]
    for face in mesh.faces:
        bm.faces.new([vertices[i] for i in face])
    for z, edges in land.items():
        loop = [vertices[i] for i in mouths[z]]
        edges.extend(bm.edges.get((loop[i - 1], v)) for i, v in enumerate(loop))
        bmesh.ops.triangle_fill(bm, edges=edges, use_beauty=True)


def screw():
    mesh = Mesh()
    angles = circle_angles(112)
    thread_start = 15.94
    thread_end = 85.48
    bottom = mesh.lathe(
        [
            (12.44, 0),
            (12.44, 4.13),
            (12.79, 4.42),
            (14.94, 4.42),
            (15.17, 4.59),
            (15.17, 5.01),
            *fillet(15.38, 5.01, 0.21, -75, 75, 7),
            (15.65, 4.72),
            (15.73, 4.54),
            (thread_start, MINOR_RADIUS),
        ],
        angles,
    )
    top = mesh.ring(thread_end, MINOR_RADIUS, angles)

    depth = MAJOR_RADIUS - MINOR_RADIUS
    flank = depth * tan(radians(14.5))
    crest = (PITCH / 2 - flank) / 2
    root = crest + flank
    # Small crest and root breaks remove knife edges from the 29 degree form.
    half = [
        (crest - 0.060, 1),
        (crest - 0.017, 0.987),
        (crest + 0.013, 0.950),
        (root - 0.013, 0.050),
        (root + 0.017, 0.013),
        (root + 0.060, 0),
    ]
    phases = half + [(PITCH - phase, height) for phase, height in reversed(half)]
    first_turn = floor(thread_start / PITCH) - 1
    last_turn = floor(thread_end / PITCH)
    columns = []
    for index, angle in enumerate(angles):
        shift = PITCH * index / len(angles)
        column = [(-inf, bottom[index])]
        for turn in range(first_turn, last_turn + 1):
            for step, (phase, height) in enumerate(phases):
                z = turn * PITCH + phase + shift
                if not thread_start + 1e-8 < z < thread_end - 1e-8:
                    continue
                runout = min(1, (z - thread_start) / 1.65, (thread_end - z) / 1.85)
                gain = runout * runout * (3 - 2 * runout)
                radius = MINOR_RADIUS + depth * height * gain
                column.append((turn * len(phases) + step, mesh.vertex(polar(z, radius, angle))))
        column.append((inf, top[index]))
        columns.append(column)
    wrap_thread(mesh, columns, len(phases))

    mesh.lathe(
        [
            (85.69, 4.40),
            (85.96, 4.17),
            (86.27, 4.00),
            (88.45, 4.00),
            (88.74, 3.95),
            (89.17, 3.61),
            (89.68, 3.20),
            (89.96, 3.09),
            (90.22, 3.06),
            *fillet(93.15, 0, 4.08, -41, 90, 24)[:-1],
            (97.23, 0),
        ],
        angles,
        top,
    )
    return mesh


def swivel_pad():
    mesh = Mesh()
    mesh.lathe(
        [
            # A swaged spherical socket retains the ball above the narrow neck.
            (97.46, 0),
            *fillet(93.15, 0, 4.31, 90, -36, 24)[1:],
            (90.35, 3.49),
            (90.13, 3.57),
            (89.40, 4.34),
            *fillet(89.82, 5.88, 0.42, -90, 0, 6),
            (91.74, 6.30),
            (92.06, 6.38),
            (92.41, 6.52),
            (94.01, 7.44),
            (94.36, 7.80),
            (94.61, 8.40),
            *fillet(96.00, 10.75, 0.85, -90, 0, 8),
            *fillet(99.25, 10.85, 0.75, 0, 90, 8),
            (100, 0),
        ],
        circle_angles(144),
    )
    return mesh


def hub_boundary(tangent):
    quarter_steps = 48
    quarter = [(tangent - 0.08) * index / 15 for index in range(15)]
    quarter.extend(tangent - offset for offset in (0.08, 0.05, 0.028, 0.012, 0))
    bore_steps = len(quarter) - 1
    remaining = quarter_steps - bore_steps
    quarter.extend(
        tangent + (pi / 2 - tangent) * index / remaining for index in range(1, remaining + 1)
    )
    half = [-angle for angle in reversed(quarter[1:])] + quarter[:-1]
    return half, range(quarter_steps - bore_steps, quarter_steps + bore_steps + 1)


def cross_drilled_hub():
    mesh = Mesh()
    outer_radius = 6.9
    bore_radius = 3.24
    mouth_radius = 3.78
    tangent = asin(mouth_radius / outer_radius)
    half, cut = hub_boundary(tangent)
    angles = half + [angle + pi for angle in half]

    upper = []
    lower = []
    for angle, half_angle in zip(angles, half * 2):
        x, y, _ = polar(BORE_HEIGHT, outer_radius, angle)
        if abs(half_angle) < tangent:
            height = sqrt(mouth_radius**2 - y**2)
            lower.append(mesh.vertex((x, y, BORE_HEIGHT - height)))
            upper.append(mesh.vertex((x, y, BORE_HEIGHT + height)))
        else:
            vertex = mesh.vertex((x, y, BORE_HEIGHT))
            lower.append(vertex)
            upper.append(vertex)

    for mouth, limit, profile in (
        (
            upper,
            14.25,
            [
                *fillet(14.25, 6.15, 0.75, 0, 90)[1:],
                (15.00, 5.13),
                (14.51, 4.64),
                *fillet(12.44, 4.40, 0.24, 0, -90, 5),
                (12.20, 0),
            ],
        ),
        (
            lower,
            0.75,
            [
                *fillet(0.75, 6.15, 0.75, 0, -90)[1:],
                (0, 0),
            ],
        ),
    ):
        # Shared meridians keep each strip planar up to the drilled edge.
        mesh.lathe([(limit, outer_radius), *profile], angles, mouth)

    throats = []
    ratio = bore_radius / mouth_radius
    for direction, columns in (
        (1, list(cut)),
        (-1, [len(half) + index for index in reversed(cut)]),
    ):
        mouth = [lower[index] for index in columns]
        mouth.extend(upper[index] for index in reversed(columns[1:-1]))
        throat = [
            mesh.vertex((x - direction * 0.56, y * ratio, BORE_HEIGHT + (z - BORE_HEIGHT) * ratio))
            for x, y, z in (mesh.verts[vertex] for vertex in mouth)
        ]
        mesh.bridge(mouth, throat)
        throats.append(throat)
    mesh.bridge(*throats)
    return mesh


def sliding_handle():
    mesh = Mesh()
    shaft_radius = 3.05
    ball_radius = 4.35
    blend = 0.6
    blend_center = sqrt((ball_radius + blend) ** 2 - (shaft_radius + blend) ** 2)
    join = atan2(shaft_radius + blend, blend_center)
    ball = [(0, 0)]
    for index in range(1, 33):
        angle = (pi - join) * index / 32
        ball.append((ball_radius * (1 - cos(angle)), ball_radius * sin(angle)))
    for index in range(1, 6):
        angle = join - pi + (pi / 2 - join) * index / 5
        ball.append(
            (
                ball_radius + blend_center + blend * cos(angle),
                shaft_radius + blend + blend * sin(angle),
            )
        )

    profile = [(-26.5 + x, radius) for x, radius in ball]
    profile.extend((38.5 - x, radius) for x, radius in reversed(ball))
    mesh.lathe(profile, circle_angles(96))
    mesh.verts = [(x, y, BORE_HEIGHT + z) for y, z, x in mesh.verts]
    return mesh


def export_3mf(parts):
    types = (
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>'
        "</Types>"
    )
    relations = (
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Target="/3D/3dmodel.model" Id="rel0" '
        'Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>'
    )
    xml = [
        '<model unit="millimeter" xml:lang="en-US" '
        'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02"><resources>'
    ]
    graph = bpy.context.evaluated_depsgraph_get()
    for i, obj in enumerate(parts, 1):
        evaluated = obj.evaluated_get(graph)
        mesh = evaluated.to_mesh()
        mesh.calc_loop_triangles()
        print(obj.name, len(mesh.vertices), "vertices,", len(mesh.loop_triangles), "triangles")
        xml.append(f'<object id="{i}" type="model" name="{obj.name}"><mesh><vertices>')
        xml.extend('<vertex x="%.9g" y="%.9g" z="%.9g"/>' % tuple(v.co) for v in mesh.vertices)
        xml.append("</vertices><triangles>")
        xml.extend(
            '<triangle v1="%d" v2="%d" v3="%d"/>' % tuple(t.vertices) for t in mesh.loop_triangles
        )
        xml.append("</triangles></mesh></object>")
        evaluated.to_mesh_clear()
    xml.append("</resources><build>")
    xml.extend(f'<item objectid="{i}"/>' for i in range(1, len(parts) + 1))
    xml.append("</build></model>")
    with ZipFile(ROOT / "clamp_blender_v2.3mf", "w", ZIP_DEFLATED, compresslevel=4) as archive:
        archive.writestr("[Content_Types].xml", types)
        archive.writestr("_rels/.rels", relations)
        archive.writestr("3D/3dmodel.model", "".join(xml))


def build_clamp():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    parts = [casting()]
    for name, make_mesh in (
        ("Lead screw", screw),
        ("Swivel pad", swivel_pad),
        ("Cross drilled hub", cross_drilled_hub),
        ("Sliding handle", sliding_handle),
    ):
        mesh = make_mesh()
        parts.append(mesh_object(name, mesh.verts, mesh.faces))
    for obj in parts:
        finish(obj)
    export_3mf(parts)
    return parts


if __name__ == "__main__":
    build_clamp()
