"""Compact cine prime. Run with Blender in background mode. All dimensions in mm."""
from math import acos, asin, atan2, cos, hypot, pi, radians, sin, sqrt, tan, tau
from pathlib import Path
import zipfile
from xml.etree import ElementTree as ET

import bmesh
import bpy


THROW = radians(-29.5)


def rounded(profile):
    """Tangent circular fillets on a turning profile of (station, radius[, fillet, cuts])."""
    path = []
    for i, point in enumerate(profile):
        x, y = point[:2]
        if len(point) == 2:
            path.append(point)
            continue
        r, cuts = point[2:]
        a, b = profile[i-1][:2]
        c, d = profile[(i+1) % len(profile)][:2]
        incoming = atan2(y-b, x-a)
        turn = (atan2(d-y, c-x) - incoming + pi) % tau - pi
        setback = r * tan(abs(turn) / 2)
        sign = 1 if turn > 0 else -1
        cx = x - setback*cos(incoming) - sign*r*sin(incoming)
        cy = y - setback*sin(incoming) + sign*r*cos(incoming)
        for k in range(cuts+1):
            t = incoming + turn*k/cuts
            path.append((cx + sign*r*sin(t), cy - sign*r*cos(t)))
    return path


class Loft:
    """Closed sections in cyclic order, joined by quads or a change of sampling rate."""

    def __init__(self):
        self.vertices = []
        self.faces = []

    def section(self, points):
        start = len(self.vertices)
        self.vertices.extend(points)
        return range(start, len(self.vertices))

    def circle(self, x, r, n):
        if r == 0:
            return self.section([(x, 0, 0)])
        return self.section((x, r*cos(THROW + tau*i/n), r*sin(THROW + tau*i/n))
                            for i in range(n))

    def join(self, a, b):
        n, m = len(a), len(b)
        if n == m:
            self.faces.extend((a[i-1], a[i], b[i], b[i-1]) for i in range(n))
        elif n == 1 or m == 1:
            edge, pole = (a, b) if m == 1 else (b, a)
            self.faces.extend((edge[i-1], edge[i], pole[0]) for i in range(len(edge)))
        else:
            i = j = 0
            while i < n or j < m:
                if (2*i+1)*m <= (2*j+1)*n:
                    self.faces.append((a[i % n], a[(i+1) % n], b[j % m]))
                    i += 1
                else:
                    self.faces.append((a[i % n], b[(j+1) % m], b[j % m]))
                    j += 1

    def bridge(self, sections, closed=False):
        for a, b in zip(sections, sections[1:]):
            self.join(a, b)
        if closed:
            self.join(sections[-1], sections[0])

    def turn(self, profile, n=288):
        return [self.circle(x, r, n) for x, r in rounded(profile)]

    def object(self, name):
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(self.vertices, [], self.faces)
        bm = bmesh.new()
        bm.from_mesh(mesh)
        bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_edges], context="VERTS")
        bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
        assert all(e.is_contiguous for e in bm.edges), f"Open or reversed edge in {name}"
        bm.to_mesh(mesh)
        bm.free()
        obj = bpy.data.objects.new(name, mesh)
        bpy.context.collection.objects.link(obj)
        return obj


def mount():
    body = Loft()
    # The outer flange carries three dogs. Short eased ramps break the lug corners.
    rear = [
        (-47.14, 23.7), (-45.18, 23.7), (-44.96, 23.92), (-44.96, 25.32),
        (-44.6, 25.68), (-42.64, 25.68, .28, 4), (-42.64, 28.7)
    ]
    outline = []
    for i in range(3):
        base = radians(27 + i*120)
        curve = [(-19.1, 0), (-18.55, .07), (-18.2, .22),
                 (-17.68, 2.25), (-17.35, 2.49), (-16.95, 2.62), (-16.3, 2.66)]
        shape = curve + [(j, 2.66) for j in range(-16, 17)]
        shape.extend((-a, h) for a, h in reversed(curve))
        shape.extend((20+j, 0) for j in range(81))
        outline.extend((base + radians(a), h) for a, h in shape)

    def flange(x, r, f=0):
        return body.section((x, (r+f*h)*cos(a), (r+f*h)*sin(a)) for a, h in outline)

    rings = [flange(-49, 23.36), flange(-49, 23.58, .48),
             flange(-48.73, 23.85, .48), flange(-47.5, 23.85, .48),
             flange(-47.27, 23.74, .44)]
    rings.extend(flange(x, r) for x, r in rounded(rear))
    for x, r, f in [(-42.64, 28.84, 1), (-42.34, 29.14, 1),
                    (-40.28, 29.14, 1), (-39.98, 28.84, 1), (-39.98, 28.63, 0)]:
        rings.append(flange(x, r, f))
    rings += [flange(x, r) for x, r in rounded([
        (-39.98, 28.47), (-39.72, 28.47), (-39.72, 28.75), (-38.1, 28.75),
        (-37.85, 28.5), (-37.85, 25.3, .18, 3), (-35.35, 25.3), (-35.05, 25),
        (-35.05, 22.1), (-35.32, 21.83), (-40.43, 21.83),
        (-40.43, 19.55), (-40.7, 19.28), (-41.61, 19.28),
        (-41.86, 19.53), (-41.86, 20.53, .16, 3), (-45.52, 20.53),
        (-45.78, 20.79), (-45.78, 21.4, .18, 3), (-48.64, 21.4),
        (-49, 21.76)
    ])]
    body.bridge(rings, closed=True)
    return body.object("Bayonet mount")


def barrel():
    # Turn from the mount over the two bearing lands and back down the optical bore.
    profile = [
        (-37.59, 29.58), (-37.04, 30.13), (-29.17, 30.13, 1.24, 6),
        (-24.63, 34.45, .92, 5), (-22.65, 34.45), (-22.5, 34.3),
        (-22.5, 34.02), (-22.24, 34.02), (-22.24, 34.3),
        (-22.09, 34.45), (-17.75, 34.45), (-17.5, 34.2),
        (-17.5, 32.66, .22, 3), (-11.86, 32.66, .22, 3),
        (-11.86, 34.19), (-11.6, 34.45),
        (-9.24, 34.45), (-9.05, 34.26), (-9.05, 32.66, .23, 3),
        (22.68, 32.66, .26, 4), (22.68, 33.39),
        (22.94, 33.65), (23.61, 33.65), (24.35, 34.39), (27.79, 34.39, .36, 4), (27.79, 32.97),
        (27.49, 32.67), (26.98, 32.67), (26.98, 32.33),
        (27.39, 32.33), (27.66, 32.06), (27.66, 29.04, .32, 4),
    ]
    # Shallow concentric serrations cut into the sloping light trap.
    for i in range(8):
        x, r = 27.1 - .51*i, 28.48 - .865*i
        profile.extend([(x, r), (x-.34, r-.185), (x-.34, r-.43),
                        (x-.135, r-.58), (x-.135, r-.72)])
    profile += [
        (22.92, 21.46), (22.92, 21.05), (23.42, 21.05),
        (23.65, 20.82), (23.65, 20.6), (23.38, 20.33),
        (22.93, 20.33), (22.93, 18.73), (22.47, 18.27),
        (22.47, 17.76), (22.19, 17.48),
        (21.5, 17.48), (21.5, 18.47, .12, 3), (16.15, 18.47, .15, 3),
        (16.15, 17.45), (15.9, 17.2), (13.47, 17.2),
        (13.16, 17.51), (13.16, 19.6, .35, 4), (-29.9, 19.6),
        (-30.14, 19.84), (-30.14, 21.8, .26, 4), (-34.5, 21.8),
        (-34.77, 22.07), (-34.77, 25.58, .2, 3), (-37.31, 25.58), (-37.59, 25.86)
    ]
    body = Loft()
    body.bridge(body.turn(profile), closed=True)
    return body.object("Main lens barrel")


def optic():
    # A spherical front surface and a shallow rear curve with a ground edge bevel.
    glass = Loft()
    rings = [glass.circle(25.55, 0, 1)]
    for i in range(1, 41):
        a = i * asin(18.08/37) / 40
        rings.append(glass.circle(25.55 - 37*(1-cos(a)), 37*sin(a), min(32*i, 288)))
    rings += glass.turn([(20.56, 18.18), (16.78, 18.18), (16.52, 17.92)])
    for i in range(15, -1, -1):
        r = 17.63*i/15
        rings.append(glass.circle(15.14 + 114 - sqrt(114**2-r**2), r, min(32*i, 288)))
    glass.bridge(rings)
    return glass.object("Front optical element")


def teeth(body, left, right, count):
    """20 degree, module 0.8 involute. The axial relief follows both tooth flanks."""
    pitch = .4*count
    base = pitch*cos(radians(20))
    inv = tan(radians(20)) - radians(20)
    root = pitch - 1
    step = tau/count

    def flank(dr):
        pressure = acos(base/(pitch+dr))
        return .25 + (inv - (tan(pressure)-pressure))/step

    side = [(.43, 0), (.388, .04), (flank(-.86), .14),
            (flank(-.53), .47), (.25, 1), (flank(.41), 1.41),
            (flank(.72), 1.72), (flank(.8)-.019, 1.8)]
    tooth = [(0, 0)] + [(.5-a, h) for a, h in side] + [(.5+a, h) for a, h in reversed(side)]
    outline = [(THROW+step*(i+t), h) for i in range(count) for t, h in tooth]

    def edge(x, direction):
        sections = [body.section((x, (root-.25)*cos(a), (root-.25)*sin(a))
                                 for a, _ in outline)]
        for setback, dr in [(.045, -.14), (.092, -.065), (.19, 0)]:
            sections.append(body.section(
                (x+direction*(setback+.41*h), (root+h+dr)*cos(a), (root+h+dr)*sin(a))
                for a, h in outline))
        return sections

    return edge(left, 1) + edge(right, -1)[::-1]


def aperture():
    body = Loft()
    rings = body.turn([(-17.23, 33.25), (-17.23, 34.9), (-17.13, 35.22)])
    rings += teeth(body, -17.13, -12.23, 92)
    rings += body.turn([(-12.23, 35.22), (-12.13, 34.9), (-12.13, 33.25),
                        (-12.44, 32.94), (-16.92, 32.94)])
    body.bridge(rings, closed=True)
    return body.object("Aperture gear ring")


def throw_collar(body):
    """Replace a patch of the turned collar with an integral filleted stem."""
    center, radius, width = -3.2, 36.68, 3.68
    n, half = 432, 7
    rows = [body.circle(center+width*(i/half-1), radius, n) for i in range(2*half+1)]
    for a, b in zip(rows, rows[1:]):
        body.faces.extend((a[i], a[i+1], b[i+1], b[i]) for i in range(half, n-half))

    # Order the four sides of the opening counterclockwise in the tangent plane.
    boundary = ([rows[-1][i] for i in range(-half, half)] +
                [row[half] for row in rows[:0:-1]] +
                [rows[0][i] for i in range(half, -half, -1)] +
                [row[-half] for row in rows[:-1]])
    count = 2*len(boundary)
    samples = [tau*i/count - pi/4 for i in range(count)]

    def stem(h, r, wrap=0):
        def point(dx, y):
            distance = h + wrap*(sqrt(radius**2 - y*y) - radius)
            return (center + dx, distance*cos(THROW)-y*sin(THROW),
                    distance*sin(THROW)+y*cos(THROW))
        if r == 0:
            return body.section([point(0, 0)])
        return body.section(point(r*cos(a), r*sin(a)) for a in samples)

    sections = [boundary]
    for i in range(10):
        a = i*pi/18
        sections.append(stem(radius+.94*(1-cos(a)), 3.53-.94*sin(a), cos(a)**2))
    grip = [(38.06, 2.59), (41.81, 2.59, .26, 4), (41.81, 3.17),
            (42.16, 3.52, .19, 3), (49.74, 3.52, .26, 4), (50.14, 3.12),
            (50.14, 2.91), (50.02, 2.79), (50.02, 0)]
    sections.extend(stem(h, r) for h, r in rounded(grip))
    body.bridge(sections)
    return rows[0], rows[-1]


def grip_band(body):
    # Fine straight knurl with rounded lands and recessed valleys.
    section = [(0, 0), (.095, .035), (.188, .31), (.255, .4),
               (.745, .4), (.812, .31), (.905, .035)]
    pattern = [(THROW + tau*(i+t)/156, h) for i in range(156) for t, h in section]
    rings = []
    for x, r, f in [(12.46, 36.89, 0), (12.74, 37.18, .64),
                    (12.97, 37.22, 1), (21.76, 37.22, 1),
                    (21.99, 37.18, .64), (22.27, 36.89, 0)]:
        rings.append(body.section((x, (r+f*h)*cos(a), (r+f*h)*sin(a)) for a, h in pattern))
    return rings


def focus():
    body = Loft()
    start, end = throw_collar(body)
    back = body.turn([
        (-8.78, 33.28), (-8.78, 34.43, .32, 3),
        (-7.28, 36.68, .47, 4), (-6.96, 36.68)
    ], 432)
    front = body.turn([(.56, 36.68), (.71, 36.83), (.71, 37.27)])
    front += teeth(body, .71, 9.79, 98)
    front += body.turn([(9.79, 37.28), (9.79, 36.68, .22, 3),
                        (11.98, 36.68, .23, 3), (12.23, 36.89)])
    front += grip_band(body)
    front += body.turn([(22.42, 36.71), (22.42, 33.26), (22.1, 32.94), (-8.44, 32.94)])
    body.bridge([end] + front + back + [start])
    return body.object("Focus gear ring")


def scallop(theta):
    # Axial position and slope per degree from a lateral petal to a vertical petal.
    knots = [(0, 43.68, 0), (11, 43.37, -.095), (20, 41.53, -.32),
             (31, 37.08, -.381), (38.4, 35.6, 0), (44, 36.94, .46),
             (56, 46.21, .64), (64, 48.88, .036), (74, 49, 0), (90, 49, 0)]
    angle = abs((theta + pi/2) % pi - pi/2) * 180/pi
    for (a, x0, m0), (b, x1, m1) in zip(knots, knots[1:]):
        if angle <= b:
            w = b-a
            t = (angle-a)/w
            return x0 + t*(w*m0 + t*(3*(x1-x0)-w*(2*m0+m1)
                                   + t*(2*(x0-x1)+w*(m0+m1))))


def hood():
    body = Loft()
    n = 480
    # Slightly narrower side petals keep the focus teeth accessible.
    thickness, fillet = 1.66, .56
    outside, inside, curve = [], [], []
    for i in range(n):
        a = THROW+tau*i/n
        outer = 40.64 - 2.12*cos(a)**2
        inner = outer-thickness
        outside.append(rounded([
            (22.94, 36.54), (24.92, 36.54, .97, 6),
            (29.35, outer, 1.24, 7), (31, outer)
        ]))
        inside.append(rounded([
            (31, inner), (29.84, inner, 1.53, 8), (28.14, inner-1.44, .57, 5),
            (28.14, 35.04), (27.79, 34.69), (23.92, 34.69),
            (23.18, 33.95), (22.96, 33.95), (22.7, 34.21), (22.7, 36.3)
        ]))
        slope = (scallop(a+.0001)-scallop(a-.0001))/.0002
        norm = hypot(outer, slope)
        curve.append((a, outer, scallop(a), outer/norm, slope/norm))

    def collar(profiles):
        return [body.section((x, r*cos(c[0]), r*sin(c[0]))
                             for (x, r), c in zip(row, curve)) for row in zip(*profiles)]

    # Roll the lip along the local normal to the scallop in the unwrapped wall.
    def lip(distance, inset):
        points = []
        for a, outer, x, dx, ds in curve:
            t = a+distance*ds/outer
            r = 40.64 - 2.12*cos(t)**2 - inset
            points.append((x-distance*dx, r*cos(t), r*sin(t)))
        return body.section(points)

    sections = collar(outside)
    for i in range(10):
        a = pi*i/18
        sections.append(lip(fillet*(1-sin(a)), fillet*(1-cos(a))))
    for i in reversed(range(10)):
        a = pi*i/18
        sections.append(lip(fillet*(1-sin(a)), thickness-fillet*(1-cos(a))))
    sections += collar(inside)
    body.bridge(sections, closed=True)
    return body.object("Petal lens hood")


def export_3mf(path, objects):
    """Export evaluated objects as a 3MF core model, with coordinates in mm."""
    ns = "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"
    ET.register_namespace("", ns)

    def q(name):
        return f"{{{ns}}}{name}"

    model = ET.Element(q("model"), {"unit": "millimeter", "{http://www.w3.org/XML/1998/namespace}lang": "en-US"})
    resources = ET.SubElement(model, q("resources"))
    build = ET.SubElement(model, q("build"))
    depsgraph = bpy.context.evaluated_depsgraph_get()

    for object_id, obj in enumerate(objects, 1):
        evaluated = obj.evaluated_get(depsgraph)
        mesh = evaluated.to_mesh()
        try:
            mesh.calc_loop_triangles()
            resource = ET.SubElement(resources, q("object"), {
                "id": str(object_id), "type": "model", "name": obj.name,
            })
            geometry = ET.SubElement(resource, q("mesh"))
            vertices = ET.SubElement(geometry, q("vertices"))
            transform = evaluated.matrix_world
            for vertex in mesh.vertices:
                x, y, z = transform @ vertex.co
                ET.SubElement(vertices, q("vertex"), {
                    "x": format(x, ".9g"), "y": format(y, ".9g"), "z": format(z, ".9g"),
                })
            triangles = ET.SubElement(geometry, q("triangles"))
            for triangle in mesh.loop_triangles:
                a, b, c = triangle.vertices
                ET.SubElement(triangles, q("triangle"), {
                    "v1": str(a), "v2": str(b), "v3": str(c),
                })
            ET.SubElement(build, q("item"), {"objectid": str(object_id)})
        finally:
            evaluated.to_mesh_clear()

    model_xml = ET.tostring(model, encoding="utf-8", xml_declaration=True)
    content_types = b'''<?xml version="1.0" encoding="UTF-8"?>\n<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/></Types>'''
    relationships = b'''<?xml version="1.0" encoding="UTF-8"?>\n<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>'''

    # Fixed ZIP timestamps keep the archive independent of the build date.
    with zipfile.ZipFile(path, "w") as archive:
        for name, data in [("[Content_Types].xml", content_types),
                           ("_rels/.rels", relationships), ("3D/3dmodel.model", model_xml)]:
            archive.writestr(zipfile.ZipInfo(name), data, compress_type=zipfile.ZIP_DEFLATED)


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    units = bpy.context.scene.unit_settings
    units.system = 'METRIC'
    units.scale_length = .001
    units.length_unit = 'MILLIMETERS'
    parts = [mount(), barrel(), aperture(), focus(), hood(), optic()]
    export_3mf(Path(__file__).with_name("cinema_prime_lens.3mf"), parts)


if __name__ == "__main__":
    main()
