"""Six-wheel exploration rover, modeled in millimeters with the nose along +X.

Run in background Blender 5.3.1 with --factory-startup --python build_model.py.
The six named resources contain closed solids separated by assembly clearances.

Verification cameras for modelator_render (orthographic, 800 x 800, color by part):
    ISO look_at((506, 535, 561), (4, 0, 75)), half extent 227, SSAA 4.
    Detail focus_box settings (minimum, maximum, azimuth, elevation, padding), SSAA 2:
    suspension  (-181,-117,20) (49,-72,160) -20 17 .01
    mast        (63,-64,151)   (100,-6,230) 130 15 .06
    dish        (-132,-1,155)  (-67,70,215) 157 19 .01
"""
from math import sin, cos, pi, sqrt, radians, atan2, hypot
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import bmesh
import bpy
from mathutils import Vector
from mathutils.geometry import tessellate_polygon
from mathutils.bvhtree import BVHTree


X, Y, Z = Vector((1, 0, 0)), Vector((0, 1, 0)), Vector((0, 0, 1))
assembly = {}


def mesh(name, vertices, faces, bevel=0, segments=2):
    data = bpy.data.meshes.new(name)
    data.from_pydata(vertices, [], faces)
    bm = bmesh.new()
    bm.from_mesh(data)
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    if bevel:
        bmesh.ops.bevel(bm, geom=list(bm.edges), offset=bevel, segments=segments,
                        profile=0.5, affect='EDGES', clamp_overlap=True)
    bm.to_mesh(data)
    bm.free()
    obj = bpy.data.objects.new(name, data)
    bpy.context.collection.objects.link(obj)
    assembly[part].append(obj)
    return obj


def bridge(faces, a, b):
    for i in range(len(a)):
        faces.append((a[i-1], a[i], b[i], b[i-1]))


def loft(name, rings, loop=False, bevel=0, segments=2):
    verts, faces, rows = [], [], []
    for ring in rings:
        start = len(verts)
        verts.extend(ring)
        rows.append(range(start, len(verts)))
    for a, b in zip(rows, rows[1:]):
        bridge(faces, a, b)
    if loop:
        bridge(faces, rows[-1], rows[0])
    else:
        faces.extend([tuple(reversed(rows[0])), tuple(rows[-1])])
    return mesh(name, verts, faces, bevel, segments)


def circle(n):
    return [(cos(2*pi*i/n), sin(2*pi*i/n)) for i in range(n)]


def lathe(name, origin, axis, profile, n=48, loop=False):
    origin, axis = Vector(origin), Vector(axis).normalized()
    u = axis.orthogonal().normalized()
    v = axis.cross(u)
    rays = [u*c + v*s for c, s in circle(n)]
    return loft(name, [[origin + axis*d + ray*r for ray in rays] for d, r in profile], loop)


def rectangle(w, h, cut=0):
    a, b = w/2, h/2
    if not cut:
        return [(-a, -b), (a, -b), (a, b), (-a, b)]
    return [(-a+cut, -b), (a-cut, -b), (a, -b+cut), (a, b-cut),
            (a-cut, b), (-a+cut, b), (-a, b-cut), (-a, -b+cut)]


def plate(name, center, u, v, outline, thickness, bevel=0, segments=2):
    normal = u.cross(v).normalized()
    return loft(name, [[Vector(center) + u*x + v*y + normal*d for x, y in outline]
                       for d in (-thickness/2, thickness/2)], bevel=bevel, segments=segments)


def box(name, center, size, bevel=0, segments=2):
    return plate(name, center, X, Y, rectangle(*size[:2]), size[2], bevel, segments)


def pocket_face(bm, normal, pockets, face=None):
    """Replace a planar face by a perforated skin, with stepped returns to each floor."""
    floors = []
    if face is None:
        face = max(bm.faces, key=lambda f: f.calc_area() if f.normal.dot(normal) > .99999 else -1)
    outer = list(face.verts)
    bm.faces.remove(face)
    loops = [outer]
    for center, u, v, profile in pockets:
        previous = None
        for depth, outline in profile:
            ring = [bm.verts.new(center + u*x + v*y - normal*depth) for x, y in outline]
            if previous is None:
                loops.append(ring)
            else:
                for i in range(len(ring)):
                    bm.faces.new([previous[i-1], previous[i], ring[i], ring[i-1]])
            previous = ring
        if u.cross(v).dot(normal) < 0:
            previous.reverse()
        floors.append(bm.faces.new(previous))
    # The tessellator uses the winding of the contours to identify islands.
    for hole in loops[1:]:
        if (hole[1].co - hole[0].co).cross(hole[2].co - hole[1].co).dot(normal) > 0:
            hole.reverse()
    verts = [vert for ring in loops for vert in ring]
    for tri in tessellate_polygon([[vert.co for vert in ring] for ring in loops]):
        bm.faces.new([verts[i] for i in tri])
    return floors


def bay(w, h, cut, depth):
    return [(d, rectangle(w-2*t, h-2*t, cut-.5*t))
            for d, t in [(0, 0), (.23, .54), (.73, .86), (depth-.4, .86), (depth, 1.26)]]


def vanes(bm, floor, normal, center, v, half_count, spacing, width, length, height):
    ribs = []
    for i in range(-half_count, half_count+1):
        h = length - (4 if abs(i) == half_count else 0)
        profile = [(-z, rectangle(width-2*t, h-2*t, .86-.48*t))
                   for z, t in [(0, -.32), (.18, -.12), (.5, 0), (height-.65, 0),
                                (height-.31, .09), (height-.09, .31), (height, .65)]]
        ribs.append((center + X*(i*spacing), X, v, profile))
    pocket_face(bm, normal, ribs, floor)


def chassis():
    rings = []
    for z, inset in [(78, 15), (96, 0), (134, 0), (152, 15)]:
        a, b, c, d = 141-inset, 69-inset, 95-inset*.35, 44-inset*(1-.65*25/46)
        rings.append([(x, y, z) for x, y in [(-c, -b), (c, -b), (a, -d), (a, d),
                                             (c, b), (-c, b), (-a, d), (-a, -d)]])
    hull = loft('Avionics pressure shell', rings, bevel=2.3, segments=5)
    bm = bmesh.new()
    bm.from_mesh(hull.data)
    bm.normal_update()
    deck = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            center = Vector((sx*37.5, sy*26.5, 152))
            deck.append((center, X, Y, bay(56, 39, 4.3, 4)))
    for face, (center, *_) in zip(pocket_face(bm, Z, deck), deck):
        vanes(bm, face, Z, center-4*Z, Y, 5, 4.72, 3.36, 34.8, 3.58)
    for s in (-1, 1):
        center = Vector((-50, s*69, 115))
        floor, = pocket_face(bm, Y*s, [(center, X, Z, bay(61, 31, 3.3, 4.2))])
        vanes(bm, floor, Y*s, center-4.2*s*Y, Z, 4, 6.35, 3.74, 26.6, 4.59)
        # Diagonal rear return faces carry a second bank of horizontal slots.
        u = Vector((46, s*25, 0)).normalized()
        normal = Vector((-25, s*46, 0)).normalized()
        base = Vector((-118, s*56.5, 115))
        slots = [(base + i*Z*6, u, Z, bay(30, 4.2, 1.35, 3)) for i in range(-2, 3)]
        pocket_face(bm, normal, slots)
    cameras = [
        (-21, 117, 29, 18, [(-27, 117, 6.7), (-15, 117, 3.45)]),
        (26, 121, 17.5, 17.5, [(26, 121, 6.95)]),
        (26, 105.3, 14, 12.6, [(26, 105.3, 5.15)]),
    ]
    pads = []
    for y, z, w, h, optics in cameras:
        mount = [(0, rectangle(w, h, 3)), (-1.2, rectangle(w, h, 3)),
                 (-1.7, rectangle(w-.9, h-.9, 2.7))]
        pads.append((Vector((141, y, z)), Y, Z, mount))
    for pad, (*_, optics) in zip(pocket_face(bm, X, pads), cameras):
        ports = []
        for cy, cz, r in optics:
            center = Vector((142.7, cy, cz))
            profile = [(d, [(c*(r-t), a*(r-t)) for c, a in circle(40)])
                       for d, t in [(0, 0), (.63, .63), (2.6, .63)]]
            ports.append((center, Y, Z, profile))
            lathe('Hazard imager bezel', center, X,
                  [(-2.51, r-.88), (.84, r-.88), (1.42, r-1.42),
                   (1.42, .56*r), (1, .49*r), (-2.51, .49*r)], 40, True)
            lathe('Optical window', center, X,
                  [(-2.51, .46*r), (.42, .46*r), (.85, .36*r), (1.02, .24*r)], 40)
        pocket_face(bm, X, ports, pad)
    pocket_face(bm, -X, [(Vector((-141, 0, 115)), Y, Z, bay(71, 29, 4.5, 2.8))])
    plate('Rear equipment door', (-140.25, 0, 115), Y, Z, rectangle(66, 24, 3), 3.9, .8, 3)
    for side in (-1, 1):
        for x in (-70, 70):
            screw((x, side*49, 152.07), Z, 1.65)
            screw((x, side*5, 152.07), Z, 1.65)
        for y in (-28, 28):
            screw((-142.26, y, 115+side*8.4), -X)
        for z in (102,128):
            screw((141.06, 39*side, z), X)
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    bm.to_mesh(hull.data)
    bm.free()
    box('Belly equipment cover', (0, 0, 76.65), (193, 81, 2.5), 1.05, 3)


def screw(center, normal, r=1.35):
    lathe('Socket head', center, normal, [(0, r), (.33, r), (.6, .79*r),
          (.6, .46*r), (.24, .46*r)], 12)


def shield(name, center, normal, u, v, outline):
    """Fold a shallow reveal around the perimeter of each armor panel."""
    corners = [Vector((x, y)) for x, y in outline]
    offsets = []
    for i, point in enumerate(corners):
        a = (corners[i-1]-point).normalized()
        b = (corners[(i+1) % len(corners)]-point).normalized()
        offsets.append((a+b)/abs(a.cross(b)))
    rings = []
    for z, inset in [(.21, .3), (.51, 0), (1.22, 0), (1.57, .35),
                     (1.57, 1.15), (1.28, 1.44), (1.28, 1.86), (1.62, 2.33)]:
        path = [p + d*inset for p, d in zip(corners, offsets)]
        rings.append([center + normal*z + u*x + v*y for x, y in path])
    loft(name, rings)


def trim():
    lathe('Mast foot ring', (82, -35, 152), Z,
          [(.2, 15), (.48, 15.5), (1.45, 15.5), (1.85, 15.1),
           (1.85, 14.6), (2.65, 14.6), (3, 14)], 64)
    for s in (-1, 1):
        lathe('Rocker bearing seal', (31, 69*s, 115), Y*s,
              [(.2, 17), (.7, 17.6), (2.35, 17.6), (2.9, 17),
               (2.9, 15.85), (3.8, 15.85), (4.1, 15.55)], 64)
        for near, far, bore, rim in [(10.72, 14.08, 8.23, 9.31), (69, 71.85, 5, 6.25)]:
            lathe('Differential retainer', (0, 0, 163), Y*s,
                  [(near, bore), (near, rim-.38), (near+.38, rim), (far-.38, rim),
                   (far, rim-.38), (far, bore)], 48, True)
        for t in (-1, 1):
            # The local vertical runs from the belt line towards the deck or belly.
            normal = (Y*(s*18) + Z*(t*15)).normalized()
            v = (Z*(t*18) - Y*(s*15)).normalized()
            z = 115+28*t
            for side in (-1, 1):
                center = Vector((side*51, s*61.5, z)) + v*.32
                outline = [(-33,-6), (-31,-8), (30,-8), (32,-6),
                           (32,6), (30,8), (-23,8), (-25,7)]
                shield('Shoulder shield', center, normal, X*side, v, outline)
                for x in (-19, 26):
                    screw(center + normal*1.68 + X*side*x, normal, 1)
            normal = (X*(s*18) + Z*(t*15)).normalized()
            v = (Z*(t*18) - X*(s*15)).normalized()
            center = Vector((s*133.5, 0, z))
            shield('End heat spreader', center, normal, Y, v, rectangle(65, 16, 2.4))
            for y in (-28, 28):
                screw(center + Y*y + normal*1.68, normal)
            for side in (-1, 1):
                u = Vector((s*46, -side*25, 0)).normalized()
                out = Vector((s*25, side*46, 0)).normalized()
                normal = (out*18+Z*t*(15*46+5.25*25)/hypot(46,25)).normalized()
                v = normal.cross(u)*s*side*t
                center = Vector((s*112.9375, side*50.325, z))
                shield('Corner heat shield', center, normal, u, v,
                      [(-19,-6), (-17,-8), (16,-8), (18,-6),
                       (12,6), (10,8), (-16,8), (-18,6)])
        for side in (-1, 1):
            u = Vector((46, -side*25, 0)).normalized()
            out = Vector((25, side*46, 0)).normalized()
            if s > 0:
                center = Vector((118, side*56.5, 115))
                shield('Fore access hatch', center, out, u, Z, rectangle(43, 31, 2.6))
                for x in (-17.5, 17.5):
                    for z in (-12, 12):
                        screw(center + out*1.68 + u*x + Z*z, out)
            for x in (-86, 86):
                screw((x, side*69.21, 115+s*13.8), Y*side)


def link(name, a, b, r):
    """Turned link with contoured seats on two cylindrical trunnions."""
    direction = (b[0]-a[0]).normalized()
    u = direction.orthogonal().normalized()
    v = direction.cross(u)
    rays = [u*c+v*s for c, s in circle(32)]

    def end(boss, d):
        center, axis, radius = boss
        transverse = d-axis*d.dot(axis)
        k = transverse.length_squared

        def saddle(ray, size):
            # Intersect a generator of the tube with the journal's clearance cylinder.
            p = ray*size
            q = p-axis*p.dot(axis)
            h = q.dot(transverse)
            t = (sqrt(h*h + k*((radius+.12)**2 - q.length_squared))-h)/k
            return center+p+d*t

        rings = [[saddle(ray, r*1.235*i/5) for ray in rays] for i in range(1, 6)]
        for t, factor in [(2.25, 1.235), (2.65, 1.19), (2.95, 1.11),
                          (3.4, 1.11), (3.65, 1.18), (5.7, 1.18),
                          (6.15, 1.09), (6.22, 1)]:
            rings.append([center + d*(radius+t) + ray*(r*factor) for ray in rays])
        return rings
    loft(name, end(a, direction) + end(b, -direction)[::-1])


def steering(x, s):
    # A single dogleg casting wraps over the tire and down to its inboard bearing.
    contour = [(74,31), (78,27), (84,27), (84,42), (76,56), (76,64),
               (86.5,74.4), (110,74.4), (112,76.4), (112,81), (110,83),
               (82.5,83), (66,67), (66,53), (74,44.5)]
    plate('Steering clevis', (x, 0, 0), Y*s, Z, contour, 16, 1.18, 4)
    lathe('Steering axle', (x, 0, 36), Y*s,
          [(84.08, 7.45), (84.63, 7.45), (85.05, 6.95), (85.05, 6), (85.8, 6)])
    lathe('Inboard hub drive', (x, 0, 36), Y*s,
          [(66.2, 4), (66.6, 4.65), (67.1, 4.65), (67.1, 6),
           (67.6, 6.5), (70.8, 6.5), (70.8, 7.4), (73.94, 7.4)])
    plate('Clevis web', (x, 65.47*s, 60), X, Z, rectangle(11, 12, 2), .94, .42)
    for z in (57, 63):
        screw((x, 64.94*s, z), -Y*s, 1.55)
    lathe('Kingpin', (x, 103*s, 0), Z,
          [(83.07, 8.45), (83.57, 8.95), (86.1, 8.95), (86.7, 8.35),
           (86.7, 7.6), (87.35, 7.6), (87.35, 7.95), (102, 7.95),
           (102.65, 7.3), (102.65, 6.3), (106.8, 6.3), (107.55, 5.55),
           (107.55, 4.3), (107.27, 4)])
    screw((x, 103*s, 107.34), Z, 2.55)
    return Vector((x, s*103, 94.7)), Z, 7.95


def suspension():
    for s in (-1, 1):
        rocker = Vector((31, s*83.5, 115)), Y, 13
        bogie = Vector((-55, s*82, 88)), Y, 11.6
        hub = Vector((0, s*80, 36)), Y, 9.85
        lathe('Rocker trunnion', (31, 0, 115), Y*s,
              [(73.3, 14.4), (74.7, 14.4), (75.4, 13.7), (75.4, 13),
               (93.9, 13), (94.6, 12.3), (94.6, 10.1), (95.3, 10.1),
               (95.9, 9.5), (95.9, 8.2), (95.4, 7.7), (95.4, 6.9),
               (96, 6.9), (96.35, 6.55)], 56)
        lathe('Bogie equalizer bearing', (-55, 0, 88), Y*s,
              [(71.3, 8), (72, 8.7), (72.6, 8.7), (72.6, 10.9),
               (73.3, 11.6), (90.2, 11.6), (90.9, 10.9), (90.9, 9.3),
               (91.6, 9.3), (92.2, 8.7), (92.2, 7.1), (91.8, 6.7),
               (91.8, 6.05), (92.6, 6.05), (92.95, 5.7)])
        lathe('Center spindle', (0, 0, 36), Y*s,
              [(68.7, 6.8), (69.4, 7.5), (71.2, 7.5), (71.2, 9.15),
               (71.9, 9.85), (86.3, 9.85), (86.95, 9.2), (86.95, 6), (88.8, 6)])
        for px, py, pz, radius in [(31, 96.41, 115, 4.8), (-55, 93.01, 88, 4.2)]:
            for c, a in circle(6):
                screw((px+c*radius, py*s, pz+a*radius), Y*s, .92)
        link('Forward rocker', rocker, steering(142, s), 5.35)
        link('Aft rocker', rocker, bogie, 4.64)
        link('Bogie drag link', bogie, steering(-142, s), 4.82)
        link('Bogie drop link', bogie, hub, 4.32)
        lathe('Differential input', (0, 0, 125), Y*s,
              [(69.2, 8.3), (71, 8.3), (71.7, 7.6), (71.7, 7.2),
               (86.6, 7.2), (87.2, 6.6), (87.2, 5.25), (88.1, 5.25), (88.6, 4.75)])
        link('Differential pushrod', (Vector((0, 79.5*s, 125)), Y, 7.2),
             (Vector((0, 79.5*s, 163)), Y, 7.6), 3.86)
    half = [(9.7, 9.2), (10.45, 8.45), (10.45, 8), (14.3, 8), (14.3, 6.2),
            (16, 6.2), (16.5, 5.7), (16.5, 4.75), (72.1, 4.75),
            (72.1, 7), (72.7, 7.6), (86.2, 7.6),
            (87, 6.8), (87, 5.65), (87.7, 5.65), (88.25, 5.1)]
    lathe('Differential cross shaft', (0, 0, 163), Y,
          [(-d, r) for d, r in half[::-1]] + half)
    # The inspection cap follows the curved crown of the cross shaft.
    rings = []
    for r in (1, 2, 3, 4, 5, 5.65):
        rings.append([(r*c, r*s, 163.1 + sqrt(9.2**2 - (r*c)**2)) for c, s in circle(48)])
    for z, r in [(172.64, 5.65), (173.07, 5.22), (173.07, 4.33), (172.75, 4.01)]:
        rings.append([(r*c, r*s, z) for c, s in circle(48)])
    loft('Differential king bolt seat', rings)
    lathe('Differential king bolt', (0, 0, 172.81), Z,
          [(0, 3.32), (.83, 3.32), (1.1, 3.04), (1.1, 1.5), (.31, 1.5)], 6)
    saddle = [(9.38*sin(radians(i)), -9.38*cos(radians(i))) for i in range(70,-71,-10)]
    plate('Differential saddle', (0, 0, 163), X, Z,
          [(-12,-10.8), (12,-10.8), (10.4,-3.21)] + saddle + [(-10.4,-3.21)], 16, .45, 3)


def wheels():
    vertices, faces = [], []
    tread_count = 24
    tread_pitch = 2 * pi / tread_count
    tread_shape = (
        (0.00, 0), (0.16, 0), (0.21, 0.04), (0.24, 0.68),
        (0.30, 1), (0.46, 1), (0.65, 1), (0.71, 0.68),
        (0.74, 0.04), (0.79, 0), (0.84, 0), (0.93, 0),
    )
    # Station across the rim, carcass radius, grouser height.
    tread_section = (
        (0, 34.58, 1.42), (1.2, 34.58, 1.42), (7.8, 34.57, 1.43),
        (12.5, 34.53, 1.40), (14.3, 34.39, 1.22), (15.25, 34.17, 0.82),
        (16.05, 33.79, 0.33), (16.68, 33.16, 0), (17, 32.26, 0),
    )
    # Radius, spoke half-angle in degrees, outboard and inboard offsets.
    spoke_section = (
        (28.65, 9.8, 11.9, 2.45), (28.49, 7.85, 11.9, 2.45),
        (28.02, 5.95, 11.9, 2.45), (27.17, 4.64, 11.95, 2.5),
        (25.85, 4.15, 12.1, 2.65), (22, 4.5, 12.3, 2.9),
        (18, 5.7, 12.45, 3.2), (14.1, 8.05, 12.6, 3.5),
        (12.2, 10.5, 12.8, 3.7), (11.2, 13, 12.95, 3.8),
        (10.8, 16, 13.0, 3.8), (10.65, 19.5, 13.0, 3.8),
    )

    def point(radius, angle, axial):
        vertices.append((radius * cos(angle), axial, radius * sin(angle)))
        return len(vertices) - 1

    def lip(radius, axial, half_width=7.5):
        ring = []
        width = radians(half_width)
        for i in range(96):
            sector, step = divmod(i + 2, 16)
            step -= 2
            angle = pi / 2 + sector * pi / 3
            if step <= 2:
                angle += width * step / 2
            else:
                angle += width + (pi / 3 - 2 * width) * (step - 2) / 12
            ring.append(point(radius, angle, axial))
        return ring

    exterior = []
    center_phase = tread_shape[5][0]
    for axial, radius, height in (
        [(-axial, radius, height) for axial, radius, height in reversed(tread_section[1:])]
        + list(tread_section)
    ):
        swing = (hypot(axial, 0.85) - 0.85) / (hypot(17, 0.85) - 0.85)
        phase = pi / 2 + tread_pitch * ((1 + center_phase) * swing - center_phase)
        ring = []
        for tooth in range(tread_count):
            for sample, (offset, elevation) in enumerate(tread_shape):
                if height == 0:
                    offset = sample / len(tread_shape)
                ring.append(point(radius + elevation * height, phase + tread_pitch * (tooth + offset), axial))
        if exterior:
            bridge(faces, exterior[-1], ring)
        exterior.append(ring)

    openings = []
    for outside, rim_profile, cap_profile, side in (
        (
            exterior[-1],
            ((32.0, 16.98), (31.7, 16.95), (31.38, 16.63), (30.98, 16.63),
             (30.72, 16.85), (30.32, 16.85), (29.94, 16.55), (29.46, 14.45),
             (28.98, 12.3)),
            ((10.39, 13.28), (10.17, 13.47), (9.63, 13.47), (9.39, 13.21),
             (8.88, 13.21), (8.66, 13.42), (8.49, 14.3), (8.20, 14.57),
             (7.17, 14.57), (6.91, 14.8), (6.63, 15.18), (6.32, 15.39),
             (5.76, 15.39)),
            2,
        ),
        (
            exterior[0],
            ((32.0, -16.98), (31.56, -16.90), (31.21, -16.58), (30.72, -16.58),
             (30.48, -16.78), (30.10, -16.78), (29.73, -16.43), (29.45, -15.90),
             (29.45, 1.50), (29.10, 2.12)),
            ((10.32, 3.52), (9.99, 2.9), (9.12, 2.9), (8.50, 2.21), (8.24, 1.50),
             (8.24, -13.6), (8.51, -14.1), (8.64, -14.55), (8.64, -16.55),
             (8.25, -17)),
            3,
        ),
    ):
        first = lip(*rim_profile[0])
        outside = outside[-len(tread_shape):] + outside[:-len(tread_shape)]
        for i in range(len(first)):
            j = (i + 1) % len(first)
            a, b, c = outside[3 * i:3 * i + 3]
            d = outside[3 * j]
            faces.extend(((a, b, first[i]), (b, c, first[j], first[i]), (c, d, first[j])))
        for radius, axial in rim_profile[1:]:
            next_ring = lip(radius, axial)
            bridge(faces, first, next_ring)
            first = next_ring

        rim_radius, rim_width, *rim_axial = spoke_section[0]
        hub_radius, hub_width, *hub_axial = spoke_section[-1]
        rim = lip(rim_radius, rim_axial[side - 2], rim_width)
        hub = lip(hub_radius, hub_axial[side - 2], hub_width)
        bridge(faces, first, rim)
        cap = hub
        for radius, axial in cap_profile:
            next_ring = lip(radius, axial, hub_width)
            bridge(faces, cap, next_ring)
            cap = next_ring
        faces.append(tuple(cap))

        spokes = []
        for s in range(6):
            row_indices = [(16 * s + k) % len(rim) for k in range(-2, 3)]
            rows = [[rim[i] for i in row_indices]]
            for station in spoke_section[1:-1]:
                radius, width = station[:2]
                axial = station[side]
                center_angle = pi / 2 + s * pi / 3
                rows.append([
                    point(radius, center_angle + radians(width) * k / 2, axial)
                    for k in range(-2, 3)
                ])
            rows.append([hub[i] for i in row_indices])
            for first_row, second_row in zip(rows, rows[1:]):
                for i in range(len(first_row) - 1):
                    faces.append((first_row[i], first_row[i + 1], second_row[i + 1], second_row[i]))
            spokes.append(rows)

        mouths = []
        for s in range(6):
            sector = range(16 * s + 2, 16 * (s + 1) - 1)
            next_spoke = spokes[(s + 1) % 6]
            mouths.append(
                [rim[i] for i in sector]
                + [row[0] for row in next_spoke[1:-1]]
                + [hub[i] for i in reversed(sector)]
                + [row[-1] for row in reversed(spokes[s][1:-1])]
            )
        openings.append(mouths)

    # Round both mouths of each opening along the in-plane angle bisector.
    fillet = 0.53
    for front, back in zip(*openings):
        normals = []
        for i, index in enumerate(front):
            x, _, z = vertices[index]
            first_x, _, first_z = vertices[front[i - 1]]
            next_x, _, next_z = vertices[front[(i + 1) % len(front)]]
            ux, uz = x - first_x, z - first_z
            vx, vz = next_x - x, next_z - z
            first_length, second_length = hypot(ux, uz), hypot(vx, vz)
            ux, uz = ux / first_length, uz / first_length
            vx, vz = vx / second_length, vz / second_length
            scale = 1 + ux * vx + uz * vz
            normals.append((-(uz + vz) / scale, (ux + vx) / scale))
        wall_edges = []
        for mouth, direction in ((front, -1), (back, 1)):
            previous = mouth
            for angle in (pi / 6, pi / 3, pi / 2):
                inset = fillet * sin(angle)
                depth = direction * fillet * (1 - cos(angle))
                ring = []
                for index, (nx, nz) in zip(mouth, normals):
                    x, axial, z = vertices[index]
                    ring.append(len(vertices))
                    vertices.append((x + nx * inset, axial + depth, z + nz * inset))
                bridge(faces, previous, ring)
                previous = ring
            wall_edges.append(previous)
        bridge(faces, *wall_edges)

    for position, x, y in (("Front", 142, 103), ("Middle", 0, 106), ("Rear", -142, 103)):
        for side, sign in (("Left", 1), ("Right", -1)):
            mesh(
                f"Wheel {position} {side}",
                [(x + vx, sign * (y + vy), 36 + vz) for vx, vy, vz in vertices],
                faces,
            )


def camera_mast():
    x_center, y_center, z_lens = 82, -35, 216.5
    up, forward, aft = (0, 0, 1), (1, 0, 0), (-1, 0, 0)

    lathe("Mast - flared pedestal", (x_center, y_center, 155.20), up, [
        (0, 13.60), (0.36, 13.96), (1.55, 13.96), (1.91, 13.60),
        (1.91, 12.51), (2.18, 12.26), (3.15, 12.26), (3.41, 12.06),
        (3.41, 11.57), (3.75, 11.19), (7.47, 9.98), (7.77, 9.79),
        (7.77, 9.30), (8.02, 9.04), (8.64, 9.04), (8.98, 8.70),
        (8.98, 6.36), (9.19, 6.14), (9.55, 6.14),
    ], n=56)
    lathe("Mast - extension tube", (x_center, y_center, 164.83), up, [
        (0, 5.76), (0.18, 6.02), (2.93, 6.02), (3.23, 5.84),
        (25.30, 5.84), (25.60, 6.00), (28.51, 6.00), (28.72, 5.79),
    ], n=56)
    lathe("Mast - lower compression collar", (x_center, y_center, 164.86), up, [
        (0, 6.13), (0, 7.87), (0.27, 8.15), (1.07, 8.15),
        (1.07, 7.90), (1.26, 7.74), (1.51, 7.74), (1.68, 7.90),
        (2.16, 7.90), (3.07, 7.24), (3.29, 6.89), (3.29, 6.13),
    ], n=56, loop=True)
    lathe("Mast - upper compression collar", (x_center, y_center, 190.71), up, [
        (0, 6.10), (0, 6.82), (0.35, 7.38), (0.92, 7.38),
        (0.92, 7.23), (1.13, 7.23), (1.28, 7.46), (2.54, 7.46),
        (2.82, 7.21), (2.82, 6.10),
    ], n=56, loop=True)
    lathe("Gimbal - pan bearing", (x_center, y_center, 193.64), up, [
        (0, 6.90), (0.29, 7.29), (0.43, 7.29), (0.43, 8.42),
        (0.75, 8.76), (1.62, 8.76), (1.73, 8.65), (1.96, 8.65),
        (2.06, 8.74), (2.59, 8.74), (2.91, 8.42),
    ], n=56)

    def extrusion(name, outline, start, end, along_x, bevel):
        vertices = [
            (depth, y_center + horizontal, height)
            if along_x else (x_center + horizontal, y_center + depth, height)
            for depth in (start, end) for horizontal, height in outline
        ]
        count = len(outline)
        faces = [tuple(range(count)), tuple(range(count, 2 * count))]
        for i in range(count):
            j = (i + 1) % count
            faces.append((i, j, count + j, count + i))
        mesh(name, vertices, faces, bevel, 3)

    extrusion("Gimbal - tilt yoke", [
        (-9.79, 196.63), (9.79, 196.63), (11.36, 197.63), (12.0, 199.03),
        (12.0, 202.63), (11.09, 203.86), (8.54, 203.86), (7.64, 202.96),
        (7.64, 198.72), (6.98, 198.56), (-6.98, 198.56), (-7.64, 198.72),
        (-7.64, 202.96), (-8.54, 203.86), (-11.09, 203.86), (-12.0, 202.63),
        (-12.0, 199.03), (-11.36, 197.63),
    ], x_center - 5.8, x_center + 5.8, True, 0.24)
    tongue = [
        (3.92 * cos(pi + pi * i / 20), 201.0 + 2.34 * sin(pi + pi * i / 20))
        for i in range(21)
    ]
    tongue.extend([(5.04, 203.90), (-5.04, 203.90)])
    extrusion("Gimbal - camera cradle", tongue, -7.17, 7.17, False, 0.14)
    for sign, side in ((-1, "left"), (1, "right")):
        lathe(f"Gimbal - {side} tilt trunnion", (x_center, y_center + sign * 12.09, 200.02),
              (0, sign, 0), [
                  (0, 3.27), (0.27, 3.62), (0.93, 3.62), (1.04, 3.51),
                  (1.28, 3.51), (1.40, 3.62), (2.05, 3.62), (2.52, 3.27),
                  (2.52, 2.28), (2.32, 2.08), (2.29, 1.79), (2.42, 1.66),
                  (2.55, 1.52),
              ], n=48)

    # Share the centerline edges so both lens cavities are cut into one shell.
    half_width, half_height, corner, lens_spacing = 27.0, 12.5, 3.2, 13.5
    rim_steps, seam_steps = 64, 24
    seam_start = atan2(-half_height, -lens_spacing)
    seam_end = -seam_start
    angles = [seam_start + (seam_end - seam_start) * i / rim_steps for i in range(rim_steps + 1)]
    angles.extend(seam_end + (2 * pi + seam_start - seam_end) * i / seam_steps
                  for i in range(1, seam_steps))
    outline = []
    for i, angle in enumerate(angles):
        dy, dz = cos(angle), sin(angle)
        if i == 0 or i >= rim_steps:
            outline.append((0.0, max(-half_height, min(half_height, -lens_spacing * dz / dy))))
            continue
        y_edge = half_width if dy > 0 else 0
        z_edge = half_height if dz > 0 else -half_height
        radius = min(
            (y_edge - lens_spacing) / dy if abs(dy) > 1e-8 else float("inf"),
            z_edge / dz if abs(dz) > 1e-8 else float("inf"),
        )
        corner_y = half_width - corner
        corner_z = z_edge - (corner if dz > 0 else -corner)
        if lens_spacing + radius * dy > corner_y and abs(radius * dz) > abs(corner_z):
            offset_y = lens_spacing - corner_y
            projection = offset_y * dy - corner_z * dz
            radius = -projection + sqrt(projection**2 - offset_y**2 - corner_z**2 + corner**2)
        outline.append((lens_spacing + radius * dy, radius * dz))

    vertices, faces = [], []

    def add_vertex(coordinate):
        index = len(vertices)
        vertices.append(coordinate)
        return index

    positive = [
        add_vertex((95.0, y_center + y * 25.90 / half_width, z_lens + z * 11.40 / half_height))
        for y, z in outline
    ]
    negative = [
        positive[i] if y == 0 else
        add_vertex((95.0, y_center - y * 25.90 / half_width, z_lens + z * 11.40 / half_height))
        for i, (y, z) in enumerate(outline)
    ]
    perimeter = outline[:rim_steps + 1] + [(-y, z) for y, z in reversed(outline[1:rim_steps])]
    surface = positive[:rim_steps + 1] + negative[1:rim_steps][::-1]
    for depth, width, height in [
        (94.87, 26.24, 11.74), (94.52, 26.61, 12.11), (94.13, 26.91, 12.41),
        (93.85, 27.00, 12.50), (69.42, 27.00, 12.50), (69.12, 26.91, 12.41),
        (68.77, 26.65, 12.15), (68.50, 26.07, 11.57),
    ]:
        ring = [
            add_vertex((depth, y_center + width * y / half_width, z_lens + height * z / half_height))
            for y, z in perimeter
        ]
        bridge(faces, surface, ring)
        surface = ring
    faces.append(tuple(surface))
    for sign, surface in ((1, positive), (-1, negative)):
        for depth, radius in [
            (95.00, 9.73), (94.65, 9.35), (92.90, 9.35), (92.45, 8.95),
            (88.45, 8.95), (87.95, 8.45), (87.65, 8.45),
        ]:
            ring = [
                add_vertex((depth, y_center + sign * (lens_spacing + radius * cos(angle)),
                            z_lens + radius * sin(angle)))
                for angle in angles
            ]
            bridge(faces, surface, ring)
            surface = ring
        faces.append(tuple(surface))
    mesh("Stereo camera - chamfered head housing", vertices, faces)

    for sign, side in ((-1, "left"), (1, "right")):
        origin = (0, y_center + sign * lens_spacing, z_lens)
        lathe(f"Stereo camera - {side} optical barrel", origin, forward, [
            (90.45, 7.05), (90.45, 8.42), (90.78, 8.85), (92.39, 8.85),
            (92.92, 9.25), (95.14, 9.25), (95.27, 9.73), (95.57, 10.10),
            (95.92, 10.10), (96.01, 9.97), (96.22, 9.97), (96.31, 10.06),
            (96.55, 9.97), (96.98, 9.48), (96.98, 8.17), (96.55, 7.99),
            (94.15, 7.99), (93.53, 7.64), (92.00, 7.64), (91.47, 7.05),
        ], n=72, loop=True)
        lathe(f"Stereo camera - {side} inset retaining ring", origin, forward, [
            (92.98, 6.69), (92.98, 7.41), (93.17, 7.54), (93.53, 7.54),
            (94.16, 7.88), (96.08, 7.88), (96.31, 7.66), (96.31, 7.23),
            (96.14, 7.03), (95.97, 7.03), (95.63, 6.69),
        ], n=72, loop=True)
        lens_profile = [(92.95, 3.80), (93.06, 5.30), (93.34, 6.42), (93.60, 6.55), (93.84, 6.55)]
        lens_profile.extend((95.37 - 0.029 * radius**2, radius) for radius in
                            (6.49, 6.18, 5.75, 5.21, 4.61, 3.93, 3.18, 2.35, 1.51, 0.68, 0.20))
        lathe(f"Stereo camera - {side} convex optical lens", origin, forward, lens_profile, n=72)

    def cover(name, origin, normal, width, height, radius):
        ox, oy, oz = origin
        nx, ny, _ = normal
        vertices = []
        section = [
            (side_u, side_v, cos(angle), sin(angle))
            for quadrant, (side_u, side_v) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1)))
            for angle in ((quadrant + i / 6) * pi / 2 for i in range(7))
        ]
        for depth, inset in [(0, 0.25), (0.23, 0), (0.52, 0), (0.78, 0.34)]:
            for side_u, side_v, du, dv in section:
                u = side_u * (width - radius) + du * (radius - inset)
                v = side_v * (height - radius) + dv * (radius - inset)
                vertices.append((ox + nx * depth - ny * u, oy + ny * depth + nx * u, oz + v))
        count = len(section)
        faces = [tuple(range(count)), tuple(range(3 * count, 4 * count))]
        for i in range(3 * count):
            j = (i // count) * count + (i + 1) % count
            faces.append((i, j, j + count, i + count))
        mesh(name, vertices, faces)

    screw_profile = [
        (0, 0.85), (0.15, 1.06), (0.51, 1.06), (0.66, 0.91),
        (0.66, 0.56), (0.43, 0.46), (0.27, 0.46),
    ]
    for sign, side in ((-1, "left"), (1, "right")):
        normal = (0, sign, 0)
        cover(f"Stereo camera - {side} end plate", (81.93, y_center + sign * 27.10, z_lens),
              normal, 11.03, 7.55, 2.40)
        for x in (74.06, 89.80):
            for z in (z_lens - 4.60, z_lens + 4.60):
                lathe("Stereo camera - end plate fastener", (x, y_center + sign * 27.97, z),
                      normal, screw_profile, n=12)
    cover("Stereo camera - rear service plate", (68.38, y_center, z_lens),
          aft, 20.60, 7.85, 2.40)
    for y in (y_center - 17.60, y_center + 17.60):
        for z in (z_lens - 4.72, z_lens + 4.72):
            lathe("Stereo camera - rear plate fastener", (67.52, y, z), aft, screw_profile, n=12)
    lathe("Stereo camera - sealed rear connector", (67.51, y_center, z_lens), aft, [
        (0, 3.95), (0.23, 4.18), (0.57, 4.18), (0.84, 3.81),
        (1.79, 3.81), (2.07, 3.48), (2.07, 2.77), (1.83, 2.57),
        (1.85, 2.06), (2.03, 1.88),
    ], n=48)
    for z in (z_lens - 5.65, z_lens + 5.65):
        lathe("Stereo camera - front fastener", (95.10, y_center, z), forward, screw_profile, n=12)


def antenna():
    vertex = Vector((-108, 34, 179))
    axis = Vector((0.66, 0, sqrt(1 - 0.66 ** 2)))
    right = Vector((axis.z, 0, -axis.x))
    across = Vector((0, 1, 0))
    vertical = (0, 0, 1)

    radius = 37.45
    curvature = 13 / 40 ** 2
    wall = 1.12
    steps = 32
    sides = 144

    radii = [radius * j / steps for j in range(1, steps + 1)]
    profile = [(r, curvature * r ** 2) for r in radii]
    slope = 2 * curvature * radius
    norm = hypot(1, slope)
    # Extend along the parabola tangent and roll the edge around a thickened bead.
    for j in range(17):
        angle = -.92 + (pi + 1.84) * j / 16
        along = 1.6 + 1.10 * sin(angle)
        normal = 1.10 * cos(angle) - wall / 2
        profile.append((
            radius + (along - slope * normal) / norm,
            curvature * radius ** 2 + (slope * along + normal) / norm,
        ))
    for r in reversed(radii):
        slope = 2 * curvature * r
        norm = hypot(1, slope)
        profile.append((
            r + wall * slope / norm,
            curvature * r ** 2 - wall / norm,
        ))
    spokes = [
        cos(2 * pi * j / sides) * right + sin(2 * pi * j / sides) * across
        for j in range(sides)
    ]
    vertices = [tuple(vertex + r * spoke + height * axis) for r, height in profile for spoke in spokes]
    front = len(vertices)
    back = front + 1
    last_ring = front - sides
    vertices += [tuple(vertex), tuple(vertex - wall * axis)]
    faces = [(front, j, (j + 1) % sides) for j in range(sides)]
    for start in range(0, last_ring, sides):
        for j in range(sides):
            following = (j + 1) % sides
            faces.append((start + j, start + sides + j, start + sides + following, start + following))
    faces.extend((back, last_ring + (j + 1) % sides, last_ring + j) for j in range(sides))
    mesh("Parabolic reflector", vertices, faces)

    lathe("Feed horn", vertex, axis, [
        (26.45, 1.67), (26.27, 1.74), (25.88, 1.95), (24.89, 2.64),
        (22.52, 4.52), (22.08, 4.69), (21.91, 4.88), (21.91, 5.09),
        (22.08, 5.29), (22.43, 5.34), (22.82, 5.20), (25.32, 3.17),
        (26.03, 2.83), (26.50, 2.80), (26.72, 2.86), (27.23, 3.25),
        (27.58, 3.42), (27.85, 3.45), (31.22, 3.45), (31.53, 3.38),
        (31.77, 3.15), (32.20, 2.96), (32.65, 2.96), (32.98, 2.82),
        (33.16, 2.57),
    ], n=64)

    foot_r = 25.3
    foot_h = curvature * foot_r ** 2
    hub_r = 3.52
    hub_h = 29.60
    dr = foot_r - hub_r
    dh = hub_h - foot_h
    length = hypot(dr, dh)
    for index in range(3):
        angle = radians(-8 + 120 * index)
        outward = cos(angle) * right + sin(angle) * across
        tangent = -sin(angle) * right + cos(angle) * across
        sides = 28
        vertices = []
        for distance, width in ((0.07, 2.13), (0.19, 2.32), (0.44, 2.38), (0.77, 2.24), (1.20, 1.87)):
            for j in range(sides):
                angle = 2 * pi * j / sides
                r = foot_r - 0.25 * distance + width * cos(angle)
                y = width * sin(angle)
                h = curvature * (r ** 2 + y ** 2) + distance
                vertices.append(tuple(vertex + r * outward + y * tangent + h * axis))
        for distance, width, tilt in (
            (2.70, 1.47, 0.46), (3.85, 1.22, 0.73), (4.53, 1.13, 1),
            (length - 4.37, 1.02, 1), (length - 3.67, 1.12, 1),
            (length - 2.70, 1.36, 0.76), (length - 1.81, 1.47, 0.36),
        ):
            for j in range(sides):
                angle = 2 * pi * j / sides
                u = width * cos(angle)
                y = width * sin(angle)
                r = foot_r - dr * distance / length + u * tilt * dh / length
                h = foot_h + dh * distance / length + u * sqrt(1 - (tilt * dh / length) ** 2)
                vertices.append(tuple(vertex + r * outward + y * tangent + h * axis))
        for clearance, width in ((0.64, 1.51), (0.22, 1.50), (0, 1.34)):
            for j in range(sides):
                angle = 2 * pi * j / sides
                y = width * sin(angle)
                r = sqrt((hub_r + clearance) ** 2 - y ** 2)
                h = hub_h + width * cos(angle)
                vertices.append(tuple(vertex + r * outward + y * tangent + h * axis))
        end = len(vertices) - sides
        faces = [tuple(reversed(range(sides)))]
        for start in range(0, end, sides):
            for j in range(sides):
                following = (j + 1) % sides
                faces.append((start + j, start + following, start + sides + following, start + sides + j))
        # Chord the curved end across the sleeve so the cap clears its cylinder.
        half = sides // 2
        quarter = sides // 4
        for j in range(-quarter, quarter):
            strip = (j, j + 1, half - j - 1, half - j)
            faces.append(tuple(dict.fromkeys(end + point % sides for point in strip)))
        mesh(f"Tripod feed strut {index + 1}", vertices, faces)

    mount = (-103, 34, 152.2)
    lathe("Antenna deck flange", mount, vertical, [
        (0, 13.95), (0.13, 14.37), (0.38, 14.65), (0.70, 14.76),
        (1.24, 14.76), (1.48, 14.66), (1.72, 14.42), (1.80, 14.16),
        (1.80, 11.33), (1.90, 11.04), (2.17, 10.83),
        (3.17, 10.69), (3.44, 10.53), (4.10, 10.53), (4.23, 10.40),
    ], n=96)
    for j in range(6):
        angle = radians(j * 60 + 30)
        bolt = (mount[0] + 12.74 * cos(angle), mount[1] + 12.74 * sin(angle), mount[2] + 1.87)
        lathe(f"Deck flange screw {j + 1}", bolt, vertical, [
            (0, 0.97), (0.10, 1.08), (0.57, 1.08), (0.73, 0.87),
        ], n=6)
    lathe("Azimuth turret", mount, vertical, [
        (4.31, 10.23), (4.36, 10.45), (4.50, 10.53), (4.83, 10.53),
        (4.92, 10.67), (5.00, 11.05), (5.16, 11.65), (5.40, 11.93),
        (5.70, 12.04), (6.28, 12.04), (6.48, 11.91), (6.57, 11.67),
    ], n=80)

    pivot = vertex - 10.24 * axis
    pivot_axis = (0, 1, 0)
    lathe("Pitch bearing barrel", pivot, pivot_axis, [
        (-4.94, 4.36), (-4.82, 4.70), (-4.60, 4.96), (-4.37, 5.12),
        (-3.82, 5.12), (-3.69, 4.98), (-3.26, 4.98), (-3.13, 5.12),
        (3.13, 5.12), (3.26, 4.98), (3.69, 4.98), (3.82, 5.12),
        (4.37, 5.12), (4.60, 4.96), (4.82, 4.70), (4.94, 4.36),
    ], n=64)
    lathe("Reflector backplate adapter", vertex, axis, [
        (-5.03, 3.48), (-4.91, 3.69), (-4.68, 3.82), (-3.95, 3.82),
        (-3.75, 4.39), (-3.45, 4.61), (-2.67, 4.61), (-2.45, 4.77),
        (-2.34, 5.04), (-2.13, 5.27), (-1.84, 5.36), (-1.53, 5.36),
        (-1.33, 5.24), (-1.20, 5.02),
    ], n=64)

    plate = [(-109.7, 158.85), (-96.8, 158.85), (-97.5, 162.46)]
    for j in range(11):
        angle = radians(38 + 18 * j)
        plate.append((pivot.x + 5.75 * cos(angle), pivot.z + 5.75 * sin(angle)))
    plate.append((-112.2, 162.12))
    count = len(plate)
    faces = [tuple(reversed(range(count))), tuple(range(count, 2 * count))]
    for j in range(count):
        following = (j + 1) % count
        faces.append((j, following, count + following, count + j))
    for side in (-1, 1):
        inner = pivot.y + side * 5.03
        outer = pivot.y + side * 7.94
        vertices = [(x, y, z) for y in (inner, outer) for x, z in plate]
        mesh(f"Pitch yoke arm {side:+d}", vertices, faces, bevel=0.56, segments=4)
        lathe(f"Pitch axle cap {side:+d}", (pivot.x, outer + side * 0.07, pivot.z), (0, side, 0), [
            (0, 3.79), (0.14, 4.02), (0.42, 4.19), (0.79, 4.19),
            (1.03, 4.00), (1.07, 3.38), (1.21, 3.23), (1.31, 2.97),
        ], n=64)


def evaluated_parts():
    depsgraph = bpy.context.evaluated_depsgraph_get()
    for title, objects in assembly.items():
        vertices, triangles, owners = [], [], []
        for obj in objects:
            evaluated = obj.evaluated_get(depsgraph)
            data = evaluated.to_mesh()
            bm = bmesh.new()
            bm.from_mesh(data)
            bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
            bad = sum(not e.is_manifold or not e.is_contiguous for e in bm.edges)
            assert not bad, f"{obj.name}: {bad} non-manifold or inconsistently wound edges"
            assert bm.calc_volume(signed=True) > 0, f"{obj.name}: inverted solid"
            bm.to_mesh(data)
            bm.free()
            data.calc_loop_triangles()
            assert all(t.area > 0 for t in data.loop_triangles), f"{obj.name}: flat triangle"
            if title == "Grouser wheels":
                ground = min((evaluated.matrix_world @ v.co).z for v in data.vertices)
                assert ground == 0, f"{obj.name}: lowest tread is at {ground} mm"
            base = len(vertices)
            vertices.extend(tuple(evaluated.matrix_world @ v.co) for v in data.vertices)
            triangles.extend(tuple(i+base for i in tri.vertices) for tri in data.loop_triangles)
            owners.extend([obj.name]*len(data.loop_triangles))
            evaluated.to_mesh_clear()
        print(title, len(vertices), "vertices", len(triangles), "triangles")
        yield title, vertices, triangles, owners


def check_clearances(parts):
    vertices, triangles, owners = [], [], []
    for _, points, faces, objects in parts:
        base = len(vertices)
        vertices.extend(points)
        triangles.extend(tuple(i+base for i in face) for face in faces)
        owners.extend(objects)
    tree = BVHTree.FromPolygons(vertices, triangles, all_triangles=True)
    for i, j in tree.overlap(tree):
        if i < j and not any(k in triangles[j] for k in triangles[i]):
            raise ValueError(f"Intersection between {owners[i]} and {owners[j]}")
    print("All solids closed and outward. No non-adjacent face-face intersections detected.")


def export(path):
    parts = list(evaluated_parts())
    check_clearances(parts)
    types = """<?xml version="1.0" encoding="UTF-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>
</Types>"""
    relationships = """<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>
</Relationships>"""
    header = """<?xml version="1.0" encoding="UTF-8"?>
<model unit="millimeter" xml:lang="en-US" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">
<metadata name="Title">Six-wheel planetary exploration rover</metadata>
<resources>
"""
    with ZipFile(path, "w", ZIP_DEFLATED, compresslevel=4) as archive:
        with archive.open("[Content_Types].xml", "w") as stream:
            stream.write(types.encode())
        with archive.open("_rels/.rels", "w") as stream:
            stream.write(relationships.encode())
        with archive.open("3D/3dmodel.model", "w") as stream:
            stream.write(header.encode())
            for i, (name, vertices, triangles, _) in enumerate(parts, 1):
                stream.write(f'<object id="{i}" type="model" name="{name}"><mesh><vertices>\n'.encode())
                stream.write(''.join('<vertex x="%.9g" y="%.9g" z="%.9g"/>\n' % p for p in vertices).encode())
                stream.write(b'</vertices><triangles>\n')
                stream.write(''.join('<triangle v1="%d" v2="%d" v3="%d"/>\n' % t for t in triangles).encode())
                stream.write(b'</triangles></mesh></object>\n')
            stream.write(b'</resources><build>\n')
            for i in range(1, len(parts)+1):
                stream.write(f'<item objectid="{i}"/>\n'.encode())
            stream.write(b'</build></model>\n')


bpy.ops.wm.read_factory_settings(use_empty=True)
units = bpy.context.scene.unit_settings
units.system = 'METRIC'
units.scale_length = 0.001
units.length_unit = 'MILLIMETERS'
for part, generate in [
    ('Main chassis', chassis),
    ('Trim and thermal panels', trim),
    ('Rocker-bogie suspension', suspension),
    ('Grouser wheels', wheels),
    ('Camera mast', camera_mast),
    ('High-gain dish antenna', antenna),
]:
    assembly[part] = []
    generate()
export(Path(__file__).with_name("planetary_rover.3mf"))
