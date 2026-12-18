"""Generate the clamp and its drawings with Python and modelator_render."""

from math import asin, cos, degrees, pi, sin, sqrt
from pathlib import Path
from time import perf_counter

from modelator_render import Camera, Scene


OUT = Path(__file__).resolve().parent
SCALE = 150 / (468.5 - 70.7)
AXIS = 185
BAR = 448.4
QUARTER = [i * pi / 16 for i in range(9)]
ANGLES = [2 * pi * i / 96 for i in range(97)]


class Mesh:
    def __init__(self):
        self.vertices = []
        self.indices = {}
        self.faces = []

    def vertex(self, p):
        # Work in the front drawing (right, down, depth), then map to XYZ in mm.
        u, v, d = key = tuple(round(x, 7) for x in p)
        if key not in self.indices:
            self.indices[key] = len(self.vertices)
            self.vertices.append(((u - AXIS) * SCALE, d * SCALE, (468.5 - v) * SCALE))
        return self.indices[key]

    def tri(self, a, b, c):
        i, j, k = self.vertex(a), self.vertex(b), self.vertex(c)
        if i != j and j != k and k != i:
            self.faces.append((i, j, k))

    def strip(self, a, b):
        for p, q, r, s in zip(a, a[1:], b[1:], b):
            self.tri(p, q, r)
            self.tri(p, r, s)

    def loft(self, rows):
        prev = None
        for row in rows:
            if prev is not None:
                self.strip(prev, row)
            prev = row

    def mirror(self):
        n = len(self.vertices)
        self.vertices += [(x, -y, z) for x, y, z in self.vertices if y]
        opposite = []
        for i in range(n):
            if self.vertices[i][1]:
                opposite.append(n)
                n += 1
            else:
                opposite.append(i)
        self.faces += [(opposite[a], opposite[c], opposite[b]) for a, b, c in self.faces]

    def part(self, name):
        return dict(name=name, vertices=self.vertices, triangles=self.faces)


def mix(a, b, t):
    return a + (b - a) * t


def ease(t):
    t = min(1, max(0, t))
    return t * t * (3 - 2 * t)


def path(start, *segments):
    """Sample consecutive line or cubic Bezier segments, sharing the joins."""
    points = [start]
    for n, *controls, end in segments:
        a = points[-1]
        for i in range(1, n + 1):
            t = i / n
            if controls:
                s = 1 - t
                points.append(tuple(s**3 * x + 3*s*t*(s*y + t*z) + t**3*w
                                    for x, y, z, w in zip(a, *controls, end)))
            else:
                points.append(tuple(mix(x, y, t) for x, y in zip(a, end)))
    return points


def normal(a, b):
    x, y = a[1] - b[1], b[0] - a[0]
    length = sqrt(x*x + y*y)
    return x / length, y / length


def round_edge(x, y, width, nx, ny, radius):
    return [(x, y, 0)] + [(x + nx*radius*(1-cos(t)), y + ny*radius*(1-cos(t)),
                           width - radius*(1-sin(t))) for t in QUARTER]


def rail(m, line, radius, start=None, end=None):
    rows = []
    for i, (x, y, w) in enumerate(line):
        nx, ny = normal(line[max(0, i-1)], line[min(i+1, len(line)-1)])
        if i in (0, len(line)-1):
            nx, ny = 0, 1 / ny
        rows.append(round_edge(x, y, w, nx, ny, radius))
    if start:
        rows[0] = start
    if end:
        rows[-1] = end
    for a, b in zip(rows, rows[1:]):
        if len(a) < len(b):
            a = [a[0]] * (len(b)-len(a)) + a
        if len(b) < len(a):
            b = [b[0]] * (len(a)-len(b)) + b
        m.strip(b, a)
    return [row[-1] for row in rows]


def depth(x, y):
    # Both diagonal ribs taper from the inner flange to the outer flange.
    d = sqrt(max(0, x-289)**2 + max(0, 166-y, y-308.5)**2)
    w = 24.5 - 8.5*ease((d-35)/14) - 2.8*ease((d-49)/42)
    if y < 166:
        w = mix(13.4 + 3.1*ease((y-102)/26), w, ease((x-204)/28))
    elif y > 308.5:
        root = 24.5 - 6*min(1, max(0, (y-336)/44))
        w = mix(root, w, ease((x-214.5)/22))
    return w


def pocket(m, border, contour, fillet=1):
    prev = border
    for i in range(1, 15):
        t = i/14
        row = []
        for (u, v, w), (a, b) in zip(border, contour):
            x, y = mix(u, a, t), mix(v, b, t)
            row.append((x, y, depth(x, y) + (w-depth(u, v))*(1-ease(t))))
        m.strip(prev, row)
        prev = row
    # Roll the two edges of the recess into a flat, continuous web.
    lip = prev
    normals = [normal(a, b) for a, b in zip([lip[-2]]+lip[:-1], lip[1:]+[lip[1]])]
    for offset, drop in [(1.0, .012), (1.8, .045), (2.45, .092), (2.93, .155),
                         (3.2, .24), (3.7, .76), (3.97, .845), (4.45, .908),
                         (5.1, .955), (5.9, .988), (6.9, 1)]:
        row = [(x + nx*offset*fillet, y + ny*offset*fillet, mix(w, 8.6, drop))
               for (x, y, w), (nx, ny) in zip(lip, normals)]
        m.strip(prev, row)
        prev = row
    center = tuple(sum(col) / len(prev[:-1]) for col in zip(*prev[:-1]))
    for p, q in zip(prev, prev[1:]):
        m.tri(p, q, center)


def fixed_jaw(m):
    # The semicircular nose blends into the narrower inner flange at the heel.
    toes, rims = [], []
    for i in range(33):
        a = pi/2 * (1-i/32)
        rims.append((182.8 - 32.3*sin(a), 32.3*cos(a), -sin(a), cos(a)))
    rims += [(x, 32.3, 0, 1) for x in (186, 190, 194, 199)]
    rims += [(199 + 23*i/20, 32.3, 0, 1) for i in range(1, 21)]
    previous = None
    for x, w, nx, nw in rims:
        heel = ease((x-201)/21)
        w -= 7.8 * heel
        bottom = 151.5 - 9.5 * ease((x-214)/8)
        top = 133.1 + 5.4 * heel
        fillet = 3.5 * (1-heel)
        col = [(x - nx*fillet*(1-sin(t)), top + fillet*(1-cos(t)),
                w - nw*fillet*(1-sin(t))) for t in QUARTER]
        col += [(x - nx*3.5*(1-cos(t)), bottom - 3.5*(1-sin(t)),
                 w - nw*3.5*(1-cos(t))) for t in QUARTER]
        col.append((col[-1][0], bottom, 0))
        u, v, d = col[0]
        h = min(1, max(0, (u-160.55)/10))
        foot = min(d, 13.7 + 2.8*h + 8*heel)
        r = 5 * h * (1-heel)
        throat = [(u, v-r*(1-sin(t)), foot+r*(1-cos(t))) for t in QUARTER]
        profile = throat + col
        col = profile
        if x >= 199:
            toes.append(throat[0])
        if x <= 199:
            f = (199-u) / (199-160.55)
            height = min(133.1, 97.7 + 24.7*f + 10.7*f*f)
            crown = round_edge(u, height, min(d, 10.6+2.8*h), 0, 1.19, 4*h)
            side = path(crown[-1], (10, throat[0]))
            col = crown + side[1:-1] + col
        if previous:
            m.strip(col, previous)
        if x == 199:
            heads, nose = side, crown
            col = profile
        previous = col
    return (heads + toes[1:])[::-1], nose


def boss(m):
    # Leave an opening in the turned wall for the lower arm of the casting.
    radius = 28.7
    z0, z1 = 332.5, 383.5
    depths = [0] + [18.5 + 3.5*sin(t) for t in QUARTER]
    angles = [asin(w/radius) for w in depths]
    angles[1:1] = [angles[1]*i/16 for i in range(1, 16)]
    angles += [mix(angles[-1], pi, i/62) for i in range(1, 63)]
    profile = [(radius-3.7*(1-cos(t)), z0-3.7*sin(t)) for t in QUARTER]
    profile += [(17.2, 328.8), (15.45, 330.55), (15.45, 385.65), (17.2, 387.4)]
    profile += [(radius-3.9*(1-sin(t)), z1+3.9*cos(t)) for t in QUARTER]
    m.loft([(AXIS + r*cos(a), z, r*sin(a)) for a in angles] for r, z in profile)
    edge = []
    for z, sign, width in [(z0, 1, 24.5), (z1, -1, 18.5)]:
        arc = [(AXIS + radius*cos(a), z, radius*sin(a)) for a in angles[:25]]
        cut = arc[:17] + [(arc[17+i][0], z+sign*3.5*(1-cos(t)), w)
                         for i, (t, w) in enumerate(zip(QUARTER[1:], depths[2:]))]
        end = round_edge(214.5, z, width, 0, sign, 3.5)
        end = path(end[0], (16, end[1])) + end[2:]
        edge.append(end)
        blend = []
        for i in range(13):
            t = i/12
            row = []
            for (x, y, w), (u, _, d) in zip(cut, end):
                slope = -.8 * w/22 * (u-x)
                row.append((mix(x, u, t), y, mix(w, d, ease(t)) + slope*t*(1-t)**2))
            blend.append(row)
        if sign == 1:
            m.loft(blend[::-1] + [arc])
            up = [row[-1] for row in blend]
        else:
            m.loft([arc] + blend)
            down = [row[-1] for row in blend]
    side = [path(a, (16, b)) for a, b in zip(up, down)]
    m.loft(map(list, zip(*side)))
    levels = [z0, *[p[1] for p in side[0]], z1]
    m.loft([(AXIS+radius*cos(a), z, radius*sin(a)) for z in levels] for a in angles[24:])
    return side[-1][::-1], edge[0], edge[1]


def frame():
    m = Mesh()
    jaw, nose = fixed_jaw(m)
    sleeve, upper, lower = boss(m)
    outside = path((199, 97.7, 13.4),
                   (36, (226.5, 80, 13.4), (257, 70.7, 13), (290, 70.7, 13)),
                   (28, (316, 70.7, 13), (338.5, 79.3, 13), (355, 94.7, 13.1)),
                   (32, (374, 112.4, 13.2), (384.2, 134, 13.3), (384.2, 165, 13.3)),
                   (32, (384.2, 309, 13.3)),
                   (32, (384.2, 335, 13.3), (373, 358, 13.3), (355, 374.5, 13.3)),
                   (28, (339, 389.2, 13.3), (318, 398.9, 13.5), (294, 398.9, 13.5)),
                   (32, (268, 398.9, 13.5), (239, 383.5, 15.1), (214.5, 383.5, 18.5)))
    inside = path((214.5, 332.5, 24.5), (25, (289, 332.5, 24.5)))
    inside += [(289+24*sin(i*pi/64), 308.5+24*cos(i*pi/64), 24.5) for i in range(1,33)]
    inside += path(inside[-1], (38, (313, 166, 24.5)))[1:]
    inside += [(289+24*cos(i*pi/64), 166-24*sin(i*pi/64), 24.5) for i in range(1,33)]
    inside += path(inside[-1], (25, (222, 142, 24.5)))[1:]
    a = rail(m, outside, 4, start=nose, end=lower)
    b = rail(m, inside, 3.5, start=upper)
    def rib(start, ctrl1, ctrl2, end):
        curve = path(start[:2], (32, ctrl1, ctrl2, end[:2]))
        return [start] + [(x, y, depth(x, y)) for x, y in curve[1:-1]] + [end]

    diagonal1 = rib(a[64], (338, 106), (318, 133), b[111])
    diagonal2 = rib(a[160], (339, 361), (318, 337), b[41])

    top = a[:64] + diagonal1[:-1] + b[111:-1] + jaw
    pocket(m, top, path((206, 106),
                        (36, (231, 90.5), (260, 82.4), (290, 82.4)),
                        (28, (311, 82.4), (334, 89.2), (334, 101)),
                        (32, (334, 111), (317, 131.5), (307, 129.7)),
                        (16, (300, 128.4), (299, 127.6), (289, 127.6)),
                        (25, (219, 127.6)),
                        (20, (211, 127.6), (205.5, 128), (202.8, 121)),
                        (10, (200.7, 115.6), (200.5, 109.4), (206, 106))), .90)
    spine = a[64:160] + diagonal2[:-1] + b[41:111] + diagonal1[::-1]
    pocket(m, spine, path((354, 118.8),
                          (32, (368, 118.8), (372.5, 142.5), (372.5, 165)),
                          (32, (372.5, 309)),
                          (32, (372.5, 330), (368, 351.5), (354, 351.5)),
                          (32, (345, 351.5), (323, 335.5), (325.3, 321.5)),
                          (16, (326, 317), (326.5, 314), (326.5, 308.5)),
                          (38, (326.5, 166)),
                          (16, (326.5, 160), (326, 157), (325.3, 151.5)),
                          (32, (323.5, 137), (344, 118.8), (354, 118.8))))
    base = a[160:-1] + sleeve[:-1] + b[:41] + diagonal2[::-1]
    pocket(m, base, path((334, 370),
                         (28, (334, 381), (314, 387.4), (294, 387.4)),
                         (32, (266, 387.4), (244, 374.6), (224, 372.8)),
                         (8, (218, 372.3), (215.5, 366), (215.5, 358.5)),
                         (8, (215.5, 351), (218, 344.5), (224, 344.5)),
                         (25, (289, 344.5)),
                         (16, (297, 344.5), (301, 343.8), (307, 342.6)),
                         (32, (319, 340.2), (334, 360.5), (334, 370))), .85)
    m.mirror()
    return m.part("Cast frame")


def turn(m, profile, angles=ANGLES, horizontal=False):
    for i, (z, r) in enumerate(profile):
        if horizontal:
            row = [(z, BAR - r*cos(a), -r*sin(a)) for a in angles]
        else:
            row = [(AXIS + r*cos(a), z, -r*sin(a)) for a in angles]
        if i:
            m.strip(prev, row)
        prev = row


def screw():
    m = Mesh()
    turn(m, [(222, 0), (222, 8.6), (223.3, 10), (238.1, 10), (239, 10.1),
             (239.8, 10.5), (240.7, 11.6), (241.5, 12)])
    # Sweep a rounded trapezoid around a right-hand helix. The two clipped
    # turns land on circular shoulders so the shank has no helical seam.
    pitch = 5.55
    section = [(0, 0), (.105, .02), (.17, .08), (.36, .91), (.425, .99),
               (.5, 1), (.575, .99), (.64, .91), (.83, .08), (.895, .02), (1, 0)]
    for k in range(-1, 34):
        for i, a in enumerate(ANGLES):
            row = []
            for phase, height in section:
                z = min(428.6, max(241.5, 241.5 + pitch*(k + i/96 + phase)))
                fade = ease(min(z-241.5, 428.6-z) / 3.8)
                r = 12 + 2.65*height*fade
                row.append((AXIS+r*cos(a), z, -r*sin(a)))
            if i:
                m.strip(row, prev)
            prev = row
    turn(m, [(428.6, 12), (429.8, 10.1), (435.4, 10.1), (435.4, 0)])
    return m.part("Threaded spindle")


def pressure_pad():
    m = Mesh()
    turn(m, [(203.1, 0), (203.1, 28.9), (203.3, 29.55), (204.3, 30.8),
             (204.8, 30.95), (214, 30.95), (214.65, 30.65), (215.4, 29.65),
             (217.7, 21.3), (218.45, 19.35), (219.65, 17.65), (221, 16.9),
             (222.3, 16.6), (230, 16.6), (231.15, 15.45), (231.45, 14.8),
             (231.45, 11.4), (230.7, 10.65), (221.2, 10.65), (221.2, 0)])
    return m.part("Swivel pad")


def drive_head():
    m = Mesh()
    radius, mouth, bore = 18.4, 9.85, 8.85
    limit = asin(mouth/radius)
    window = [asin(mouth*sin(a-pi/2)/radius) for a in ANGLES[:49]]
    half = [mix(-pi/2, -limit, i/16) for i in range(16)] + window
    half += [mix(limit, pi/2, i/16) for i in range(1, 16)]
    angles = half + [a+pi for a in half] + [1.5*pi]
    turn(m, [(436.3, 0), (436.3, 10.9), (430.1, 10.9), (428.5, 12.9), (428.5, 16.35),
             (428.8, 17.3), (429.7, 18.15), (430.6, radius)], angles)
    turn(m, [(465.8, radius), (466.75, 18), (468.15, 16.4), (468.5, 15.45),
             (468.5, 0)], angles)
    top, bottom, above, below = [], [], [], []
    for a in angles:
        x, w = AXIS + radius*cos(a), -radius*sin(a)
        h = sqrt(max(0, mouth**2 - w*w)) if abs(w) < mouth-1e-7 else 0
        top.append((x, 430.6, w))
        above.append((x, BAR-h, w))
        below.append((x, BAR+h, w))
        bottom.append((x, 465.8, w))
    m.strip(top, above)
    m.strip(below, bottom)
    # Project both countersinks onto the cylindrical wall.
    m.loft([(AXIS + sign*(sqrt(radius**2 - (r*sin(a))**2)-inset),
             BAR + r*cos(a), r*sin(a)) for a in ANGLES]
           for sign, r, inset in [(1, mouth, 0), (1, bore, 1), (-1, bore, 1), (-1, mouth, 0)])
    return m.part("Cross-drilled head")


def handle():
    m = Mesh()
    cap = [(126.1-10.95*cos(a), 11.85*sin(a)) for a in ANGLES[:35]]
    cap += [(133.45, 9.25), (133.45, 8.6), (134.05, 8.1), (135, 8.05)]
    turn(m, cap + [(402-x, r) for x, r in cap[::-1]], horizontal=True)
    return m.part("Sliding tommy bar")


def main():
    start = perf_counter()
    scene = Scene.from_parts([frame(), screw(), pressure_pad(), drive_head(), handle()])
    print(scene.save_3mf(OUT / 'clamp_direct.3mf', verify=True))
    print(scene.vertex_count, "vertices,", scene.triangle_count, "triangles,", scene.part_count, "parts")
    conflicts = scene.detect_z_fighting()
    print("Z-fighting:", conflicts)
    style = dict(ssaa=2, color_by_part=True, backface_culling=True, background=(243, 246, 250))
    sheet = scene.render_blueprint(panel_width=640, panel_height=640, padding=.245, show_grid=False, **style)
    (OUT / 'blueprint.png').write_bytes(sheet)
    camera = Camera.orbit(-45, degrees(asin(1/sqrt(3))), projection='orthographic',
                          target=(24.3, 0, 72.5), zoom=1.06)
    view = scene.render_camera(camera, width=1152, height=1408, padding=.085, **style)
    (OUT / 'iso.png').write_bytes(view)
    print(f"Completed in {perf_counter()-start:.2f} s")


if __name__ == '__main__':
    main()
