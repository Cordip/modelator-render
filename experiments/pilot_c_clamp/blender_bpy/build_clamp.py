"""Build the clamp in Blender and write the evaluated solids to a millimetre 3MF.

Run Blender in background mode with --python build_clamp.py -- OUTPUT.3mf.
The outline and turning stations use coordinates from the FRONT drawing.
"""
import sys
from math import ceil, cos, hypot, pi, sin, tau
from zipfile import ZIP_DEFLATED, ZipFile

import bmesh
import bpy
from mathutils import Vector
from mathutils.geometry import delaunay_2d_cdt, interpolate_bezier


MM = 150 / (468 - 71)
AXIS = 185
BAR = 448.3
PITCH = 2 / MM
SIDES = 80
OUTLINE_STEP = 1.3


def xyz(u, depth, v):
    return ((u - AXIS) * MM, depth * MM, (468 - v) * MM)


def part(name, verts, faces):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def boolean(obj, tool, operation):
    mod = obj.modifiers.new(operation, 'BOOLEAN')
    mod.operation = operation
    mod.solver = 'EXACT'
    mod.object = tool
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.modifier_apply(modifier=mod.name)
    bpy.data.objects.remove(tool, do_unlink=True)


def bevel(obj, width, segments):
    mod = obj.modifiers.new('Round over', 'BEVEL')
    mod.width = width * MM
    mod.segments = segments
    mod.limit_method = 'ANGLE'
    mod.angle_limit = 0.62


def smooth(x):
    x = max(0, min(1, x))
    return x * x * (3 - 2 * x)


def outline(start, *segments):
    """Sample lines and cubic Beziers in clockwise order in the drawing."""
    points = [Vector(start)]
    for seg in segments:
        a = points[-1]
        d = Vector(seg[-2:])
        if len(seg) == 2:
            count = ceil((d-a).length / OUTLINE_STEP)
            points.extend(a + (d-a) * (j / count) for j in range(1, count+1))
            continue
        b, c = Vector(seg[:2]), Vector(seg[2:4])
        length = (a-b).length + (b-c).length + (c-d).length
        points.extend(interpolate_bezier(a, b, c, d, 1 + ceil(length / OUTLINE_STEP))[1:-1])
        points.append(d)
    return points[:-1]


def casting():
    perimeter = outline(
        (161, 130), (187, 101, 236, 71, 291, 71),
        (346, 71, 384, 111, 384, 165), (384, 309),
        (384, 361, 345, 399, 293, 399),
        (260, 399, 231, 382, 208, 383), (204, 383, 202, 380, 202, 375),
        (202, 340), (202, 335, 205, 332.5, 210, 332.5), (290, 332.5),
        (303, 332.5, 313, 323, 313, 309.5), (313, 165),
        (313, 152, 303, 142, 290, 142), (224, 142),
        (219, 142, 219, 147, 214, 147), (166, 147),
        (157, 147, 154, 138, 161, 130))
    crown = outline(
        (206, 116), (206, 111, 209, 108, 215, 105),
        (238, 92, 267, 85, 291, 85), (310, 85, 331, 90, 331, 101),
        (331, 107, 324, 114, 317, 121), (307, 131, 301, 128, 290, 128),
        (219, 128), (211, 128, 206, 124, 206, 116))
    spine = outline(
        (327, 164), (327, 151, 323, 147, 335, 135),
        (342, 128, 347, 122, 353, 122), (364, 122, 370, 143, 370, 165),
        (370, 309), (370, 331, 364, 348, 353, 348),
        (347, 348, 341, 343, 334, 336), (323, 325, 327, 321, 327, 309),
        (327, 164))
    toe = outline(
        (213, 358), (213, 350, 217, 346.5, 225, 346.5), (290, 346.5),
        (303, 346.5, 308, 341, 319, 352), (326, 359, 331, 364, 331, 370),
        (331, 380, 311, 385, 293, 385), (268, 385, 244, 372, 224, 370),
        (216, 369, 213, 366, 213, 358))

    def half_width(u, v):
        # The return flange around the throat is broader than the outer rim.
        d = hypot(max(0, u-290), max(0, 165-v, v-309.5)) - 23
        spread = smooth((29-d) / 19)
        if v < 200:
            spread *= smooth((u-163) / 62)
            flare = .55 * smooth((v-122) / 15) * smooth((215-u) / 38)
        else:
            spread *= smooth((u-175) / 41)
            flare = smooth((226-u) / 26) * (1-spread)
        return 12.6 + 1.6 * smooth((65-d) / 45) + 9.8 * spread + 5 * flare

    verts, faces = [], []
    lips, rims = [[], []], []
    for loop, pocket in [(perimeter, False), (crown, True), (spine, True), (toe, True)]:
        normals = []
        for i, p in enumerate(loop):
            tangent = (loop[(i+1) % len(loop)] - p).normalized() + (p - loop[i-1]).normalized()
            normals.append(Vector((-tangent.y, tangent.x)).normalized())

        if pocket:
            # Rounded shoulder, drafted wall and fillet into the recessed web.
            profile = [(-3.3, 0), (-2.1, .025), (-1, .10), (-.3, .21),
                       (.1, .36), (1.25, .75), (1.8, .87), (2.65, .95), (4.25, 1)]
        else:
            profile = [(4.3 * (1-sin(a*pi/12)), 4.3 * (1-cos(a*pi/12)))
                       for a in range(7)]
        ends = []
        for side, sign in enumerate((-1, 1)):
            for step, (inset, fall) in enumerate(profile):
                ring = []
                for p, normal in zip(loop, normals):
                    q = p + inset * normal
                    h = half_width(*q)
                    depth = h - ((h - 7.3) * fall if pocket else fall)
                    ring.append(len(verts))
                    verts.append(xyz(q.x, sign * depth, q.y))
                    if side == 0 and step == 0:
                        rims.append(q)
                if step:
                    bridge(faces, prev, ring)
                else:
                    lips[side].extend(ring)
                prev = ring
            if pocket:
                faces.append(ring)
            else:
                ends.append(ring)
        if not pocket:
            bridge(faces, *ends)

    # Fill just the lands between the four rolled edges, leaving the three windows.
    outlines = []
    offset = 0
    for loop in [perimeter, crown, spine, toe]:
        outlines.append(list(range(offset, offset + len(loop))))
        offset += len(loop)
    # Sample the width gradient across the ribs instead of spanning it with flat fans.
    boundary = {tuple(sorted((loop[j-1], i))) for loop in outlines
                for j, i in enumerate(loop)}
    for step in range(6):
        _, _, tris, ids, _, regions = delaunay_2d_cdt(rims, [], outlines, 1, 1e-5)
        lands = [[ids[i][0] for i in tri] for tri, region in zip(tris, regions)
                 if region == [0]]
        if step == 5:
            break
        splits = []
        for tri in lands:
            for a, b in zip(tri, tri[1:] + tri[:1]):
                if a < b and (a, b) not in boundary and (rims[a]-rims[b]).length > 1.9:
                    splits.append(rims[a].lerp(rims[b], .5))
        if not splits:
            break
        rims.extend(splits)
    for sign, indices in zip((-1, 1), lips):
        for p in rims[len(indices):]:
            indices.append(len(verts))
            verts.append(xyz(p.x, sign * half_width(*p), p.y))
        faces.extend([indices[i] for i in tri] for tri in lands)
    return part('Cast frame', verts, faces)


def bridge(faces, a, b):
    faces.extend((a[j-1], a[j], b[j], b[j-1]) for j in range(len(a)))


def anvil():
    pad = outline((151, 0), (151, -18, 165, -32, 183, -32), (202, -32),
                  (212, -32, 219, -26, 219, -16), (219, 16),
                  (219, 26, 212, 32, 202, 32), (183, 32),
                  (165, 32, 151, 18, 151, 0))
    n = len(pad)
    faces = [list(range(n)), list(range(n, 2*n))]
    bridge(faces, *faces)
    obj = part('Fixed jaw', [xyz(u, d, v) for v in (133, 151.2) for u, d in pad], faces)
    bevel(obj, 3.2, 5)
    return obj


def thread(verts, faces, entry, exit_ring, internal):
    # The tap and screw share the same pitch, register and rounded trapezoid.
    profile = [(0, 0), (.115, 0), (.17, .06), (.40, .94), (.45, 1),
               (.55, 1), (.60, .94), (.83, .06), (.885, 0), (1, 0)]
    start = 236.75 + (18 * PITCH if internal else 0)
    turns = 9 if internal else 35
    steps = SIDES * turns
    rows = []
    for k in range(steps + 1):
        angle = -tau * (k % SIDES) / SIDES
        gain = smooth(min(k, steps-k) / (.63 * SIDES))
        row = []
        for phase, height in profile:
            if phase == 0 and k >= SIDES:
                row.append(rows[k-SIDES][-1])
                continue
            t = k/SIDES + phase
            if internal:
                # Relieve the first and last turn into a smooth entry bore.
                taper = smooth((min(t, turns+1-t) - 1) / .75)
                r = 16.85 - taper * (.8 + 2.7 * (1-height))
            else:
                r = 11.8 + 2.7 * gain * height
            v = start + t * PITCH
            row.append(len(verts))
            verts.append(xyz(AXIS + r*cos(angle), r*sin(angle), v))
        if k:
            prev = rows[-1]
            faces.extend((prev[j-1], prev[j], row[j], row[j-1])
                         for j in range(1, len(row)))
        rows.append(row)

    # Close the two helical runouts against planar collars.
    for j in range(SIDES):
        n = (j+1) % SIDES
        tail = j + steps - SIDES
        top = rows[0][:-1] if n == 0 else []
        bottom = rows[-1][:0:-1] if j == 0 else []
        faces.append([entry[j], entry[n], *top, rows[j+1][0], rows[j][0]])
        faces.append([rows[tail][-1], rows[tail+1][-1], exit_ring[n], exit_ring[j], *bottom])


def turn(name, profile, *, horizontal=False, bore=False):
    """Turn a sequence of (drawing ordinate, radius) stations about Z or the bar axis."""
    verts, faces, rings = [], [], []
    insert_thread = False
    for station in profile:
        if station is None:
            insert_thread = True
            continue
        v, r = station
        ring = []
        for j in range(SIDES):
            angle = -tau * j / SIDES
            x, y = r*cos(angle), r*sin(angle)
            ring.append(len(verts))
            verts.append(xyz(v, y, BAR+x) if horizontal else xyz(AXIS+x, y, v))
        if insert_thread:
            thread(verts, faces, rings[-1], ring, False)
            insert_thread = False
        elif rings:
            bridge(faces, rings[-1], ring)
        rings.append(ring)
    if bore:
        thread(verts, faces, rings[0], rings[-1], bore)
    else:
        faces.extend([rings[0], rings[-1]])
    return part(name, verts, faces)


def frame():
    body = casting()
    boolean(body, anvil(), 'UNION')
    boss = turn('Threaded boss', [
        (330.5, 16.85), (329, 18.35), (329, 24.9), (329.3, 26.3),
        (330.1, 27.5), (331.2, 28.2), (332.6, 28.5), (383.4, 28.5),
        (384.8, 28.2), (385.9, 27.5), (386.7, 26.3), (387, 24.9),
        (387, 18.35), (385.5, 16.85)], bore=True)
    boolean(body, boss, 'UNION')
    return body


def spindle():
    return turn('Lead screw', [
        (220, 6.3), (220.7, 7), (231.5, 7), (232.1, 7.6),
        (232.1, 10.4), (234, 10.4), (235, 10.6), (236.1, 11.8),
        None, (427.55, 11.8), (427.8, 11.4), (427.8, 8.5),
        (428.4, 8), (435, 8), (435.7, 7.3)])


def shoe():
    return turn('Swivel pad', [
        (203.3, 28.6), (203.5, 29.5), (204.5, 30.5), (213.7, 30.5),
        (214.6, 30.2), (215.25, 29.5), (217.5, 21), (218.5, 19.1),
        (220, 17.5), (222, 16.8), (229.5, 16.4), (230.6, 16),
        (231.2, 15), (231.2, 8.6), (230.4, 7.8), (219.1, 7.8)])


def hub():
    obj = turn('Cross drilled hub', [
        (436.6, 8.8), (429.8, 8.8), (428.7, 9.9), (428.7, 16.3),
        (429, 17.4), (429.8, 18.1), (430.8, 18.4), (464.7, 18.4),
        (465.5, 18.1), (467.7, 15.9), (468, 15.1)])
    drill = turn('Bore', [(160, 8.85), (210, 8.85)], horizontal=True)
    boolean(obj, drill, 'DIFFERENCE')
    bevel(obj, .55, 3)
    return obj


def handle():
    # Spherical stops with a narrow turned shoulder where the rod enters each end.
    cap = [(127 - 11.6*cos(j*pi/36), 11.6*sin(j*pi/36)) for j in range(1, 25)]
    cap += [(133.45, 9.35), (133.45, 8.6), (134.15, 8.05)]
    return turn('Sliding handle', cap + [(402-u, r) for u, r in reversed(cap)],
                horizontal=True)


def export(path, parts):
    types = ('<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
             '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
             '<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>'
             '</Types>')
    rels = ('<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Target="/3D/3dmodel.model" Id="rel0" '
            'Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>')
    graph = bpy.context.evaluated_depsgraph_get()
    with ZipFile(path, 'w', compression=ZIP_DEFLATED) as package:
        package.writestr('[Content_Types].xml', types)
        package.writestr('_rels/.rels', rels)
        with package.open('3D/3dmodel.model', 'w') as stream:
            stream.write(b'<model unit="millimeter" xml:lang="en-US" '
                         b'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02"><resources>')
            for i, obj in enumerate(parts, 1):
                evaluated = obj.evaluated_get(graph)
                mesh = evaluated.to_mesh()
                mesh.calc_loop_triangles()
                assert all(t.area > 0 for t in mesh.loop_triangles), obj.name
                print(obj.name, len(mesh.vertices), 'vertices,', len(mesh.loop_triangles), 'triangles')
                stream.write(f'<object id="{i}" type="model" name="{obj.name}"><mesh><vertices>'.encode())
                stream.write(''.join('<vertex x="%.6f" y="%.6f" z="%.6f"/>' % tuple(v.co)
                                     for v in mesh.vertices).encode())
                stream.write(b'</vertices><triangles>')
                stream.write(''.join('<triangle v1="%d" v2="%d" v3="%d"/>' % tuple(t.vertices)
                                     for t in mesh.loop_triangles).encode())
                stream.write(b'</triangles></mesh></object>')
                evaluated.to_mesh_clear()
            stream.write(b'</resources><build>')
            for i in range(1, len(parts)+1):
                stream.write(f'<item objectid="{i}"/>'.encode())
            stream.write(b'</build></model>')


bpy.ops.wm.read_factory_settings(use_empty=True)
units = bpy.context.scene.unit_settings
units.system = 'METRIC'
units.scale_length = 0.001
units.length_unit = 'MILLIMETERS'
export(sys.argv[sys.argv.index('--')+1], [frame(), spindle(), shoe(), hub(), handle()])
