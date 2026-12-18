"""Generate the gate valve in millimetres. Run with Blender --background --factory-startup --python."""
import math
from math import cos, sin, pi, sqrt, tau
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import bmesh
import bpy
from mathutils.geometry import tessellate_polygon


def start():
    global bm
    bm = bmesh.new()


def v(x, y, z):
    return bm.verts.new((x, y, z))


def face(vertices):
    bm.faces.new(tuple(vertices))


def bridge(a, b):
    for i in range(len(a)):
        face((a[i-1], a[i], b[i], b[i-1]))


def loft(rows):
    for a, b in zip(rows, rows[1:]):
        bridge(a, b)


def finish(name, levels=0):
    for pt in list(bm.verts):
        if not pt.link_edges:
            bm.verts.remove(pt)
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    assert all(e.is_contiguous for e in bm.edges), f"Open or inconsistently wound edge in {name}"
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    if levels:
        sub = obj.modifiers.new("Foundry radii", 'SUBSURF')
        sub.levels = sub.render_levels = levels
        sub.quality = 4


def circle(r, h, n, place=v):
    return [place(r*cos(tau*i/n), r*sin(tau*i/n), h) for i in range(n)]


def lathe(profile, n, place=v):
    rings = [circle(r, h, n, place) for r, h in profile]
    loft(rings + rings[:1])


def perimeter(a, b, c, d):
    """Walk a rectangular opening in a quad grid counterclockwise."""
    return ([(i, c) for i in range(a, b)] + [(b, j) for j in range(c, d)]
            + [(i, d) for i in range(b, a, -1)] + [(a, j) for j in range(d, c, -1)])


def perforated_band(inner, outer, pitch, radius, bottom, top, steps, place=v, cast=False):
    """Two annular lands with eight chamfered holes. Each sector wraps one bore."""
    n = 8*steps
    depth = 2 if cast else 4

    def land(z):
        rings = [circle(inner + (outer-inner)*j/depth, z, n, place) for j in range(depth+1)]
        return rings, [[rings[j][(i+k*steps) % n] for i, j in perimeter(0, steps, 0, depth)]
                       for k in range(8)]

    low, low_sectors = land(bottom)
    high, high_sectors = land(top)
    for k in range(8):
        theta = tau*(k+0.5)/8
        m = 2*(steps+depth)

        def drill(r, z):
            # The first edge of the sector runs tangentially along its inner arc.
            result = []
            for j in range(m):
                a = pi + tau*(steps/2-j)/m
                x, y = pitch+r*cos(a), r*sin(a)
                result.append(place(x*cos(theta)-y*sin(theta), x*sin(theta)+y*cos(theta), z))
            return result

        c = 0.45 if cast else 0.75
        profile = [(radius+c, bottom), (radius, bottom+c), (radius, top-c), (radius+c, top)]
        if cast:
            profile = [(radius+1.4, bottom)] + profile + [(radius+1.4, top)]
        loft([low_sectors[k]] + [drill(r, z) for r, z in profile] + [high_sectors[k]])
    return low[0], low[-1], high[0], high[-1]


def bonnet_plate(bottom, top):
    lo_in, lo_out, hi_in, hi_out = perforated_band(54, 67, 60.5, 3.35, bottom, top, 6, cast=True)
    loft([lo_out, circle(68.6, bottom, 48), circle(69, bottom+0.55, 48),
          circle(69, top-0.55, 48), circle(68.6, top, 48), hi_out])
    return lo_in, hi_in


def body():
    start()
    n = 36
    # Keep twelve intervals across the saddle and refine the larger underside.
    angles = [math.radians(12.5*j if j <= 6 else 12.5*(j-n) if j >= n-6
                           else 75+210*(j-6)/(n-12)) for j in range(n)]
    # The chest is a barrel with a prolate middle and bell-mouthed ends.
    # Open a saddle in the upper surface and a smaller one for the drain pad.
    xs = [-56, -45, -35, -25, -16, -8, 0, 8, 16, 25, 35, 45, 56]
    shell = {}
    for i, x in enumerate(xs):
        r = 56*sqrt(1-(x/84)**2)
        for j in range(n):
            if (0 < i < 12 and min(j, n-j) < 6) or (4 < i < 8 and abs(j-n//2) < 2):
                continue
            shell[i, j] = v(x, r*sin(angles[j]), r*cos(angles[j]))
    for i in range(12):
        for j in range(n):
            if (j < 6 or j >= n-6) or (4 <= i < 8 and n//2-2 <= j < n//2+2):
                continue
            face(shell[a, b % n] for a, b in perimeter(i, i+1, j, j+1))

    neck = [(61.5, 38.6), (65.5, 37.85), (71, 37.85), (80.5, 37.85), (85.6, 38.1),
            (88.9, 40), (90.2, 43), (90.7, 45.7), (90.7, 44.1),
            (90.7, 27.1), (90.7, 26.35), (90.2, 26), (87, 26), (66, 26), (50, 26), (33, 29)]
    ends = []
    for side, index in [(-1, 0), (1, 12)]:
        rings = [[shell[index, j] for j in range(n)]]
        for x, r in neck:
            rings.append([v(side*x, r*sin(angles[j]), r*cos(angles[j])) for j in range(n)])
        loft(rings)
        ends.append(rings[-1])
    loft([ends[0], [v(0, 31*sin(angles[j]), 31*cos(angles[j])) for j in range(n)], ends[1]])

    saddle = [shell[i, j % n] for i, j in perimeter(0, 12, -6, 6)]
    rows = [[] for _ in range(5)]
    for k, point in enumerate(saddle):
        x, y, _ = point.co
        a = math.atan2(y, x)
        uniform = tau*k/48 - 3*pi/4
        a += tau*round((uniform-a)/tau)
        # Run the first two courses along the chest, then turn into the vertical throat.
        start_r = math.hypot(x, y)
        blend_r = 52.3 + 2.2*cos(a)**2
        courses = [(0.54*start_r+0.46*blend_r, 0.12), (blend_r, 0.25),
                   (49.0, 0.5), (48.5, 0.8), (48.5, 1)]
        for row, (r, weight) in enumerate(courses):
            t = a + weight*(uniform-a)
            if row < 2:
                z = 56*sqrt(max(0, 1-(r*cos(t)/84)**2-(r*sin(t)/56)**2))
            else:
                height = 56*sqrt(1-(48.5*cos(t)/84)**2-(48.5*sin(t)/56)**2)
                z = (height-0.9, height+6, 54.5)[row-2]
            rows[row].append(v(r*cos(t), r*sin(t), z))
    bottom, top = bonnet_plate(64, 75.6)
    loft([saddle] + rows)
    straight = rows[-1][18:] + rows[-1][:18]
    loft([straight, circle(48.5, 58.5, 48), circle(49.6, 62.4, 48),
          circle(52, 63.95, 48), bottom])
    face(top)

    pad = [shell[i, j] for i, j in perimeter(4, 8, n//2-2, n//2+2)]
    rings = [pad]
    for r, z in [(15, -55.4), (12, -56.2), (11.4, -58.6), (10.6, -59), (9.5, -59)]:
        rings.append([v(r*cos(3*pi/4-tau*i/16), r*sin(3*pi/4-tau*i/16), z) for i in range(16)])
    loft(rings)
    face(rings[-1])
    finish("Cast valve body", 2)


def pipe_flanges():
    start()
    for sign in (-1, 1):
        def place(y, z, x):
            return v(sign*x, y, z)

        a, b, c, d = perforated_band(47.2, 65.5, 55, 6, 91, 107.5, 16, place)
        loft([b, circle(67, 92.5, 128, place), circle(67, 106, 128, place), d])
        inner = [(26.8, 91), (26, 91.8), (26, 107.75), (26.85, 108.6),
                 (29.6, 108.6), (29.6, 109.4), (30.2, 110),
                 (43.25, 110), (44, 109.25), (44, 107.9), (44.4, 107.5)]
        loft([a] + [circle(r, h, 128, place) for r, h in inner] + [c])
    finish("Pipe flanges")


def ported_surface(rings, openings):
    """Return the boundary loops left by rectangular openings in a ring grid."""
    n = len(rings[0])
    ports = []
    skip = set()
    for center, width, lo, hi in openings:
        a, b = center-width, center+width
        ports.append([rings[j][i % n] for i, j in perimeter(a, b, lo, hi)])
        skip.update((i % n, j) for i in range(a, b) for j in range(lo, hi))
    for j in range(len(rings)-1):
        for i in range(n):
            if (i, j) not in skip:
                face(rings[y][x % n] for x, y in perimeter(i, i+1, j, j+1))
    return ports


def bonnet_yoke():
    start()
    bottom, top = bonnet_plate(75.9, 87.1)
    dome = [top] + [circle(r, z, 48) for r, z in
                    [(50, 87.1), (39, 87.2), (28, 89), (18.5, 95.5),
                     (14.2, 98.4), (14.2, 101.6), (13.7, 102.2), (9.5, 102.2),
                     (9, 101.6), (9, 76.5), (9.6, 75.9), (12, 75.9)]] + [bottom]
    ears = [(i, 1, 2, 4) for i in (10, 14, 34, 38)]
    ports = ported_surface(dome, [(0, 4, 0, 4), (24, 4, 0, 4)] + ears)

    # A fork cast into the bonnet supports each eye on the gland follower.
    for sign, side, land in zip((1, 1, -1, -1), (1, -1, 1, -1), ports[2:]):
        loops = [land]
        for w, d, z in [(3.2, 8.2, 94.7), (2.55, 7.3, 98.4), (2.55, 6.8, 102),
                        (2.45, 4.7, 104.7), (2.15, 2.7, 105.4)]:
            row = []
            for i, j in perimeter(-1, 1, -1, 1):
                x = side*6.9 - i*w*(1-0.09*abs(j))
                y = 27.1 - j*d*(1-0.08*abs(i))
                row.append(v(sign*x, sign*y, z + (j*1.25 if z < 96 else 0)))
            loops.append(row)
        # Join the windows on the two cheeks by a chamfered pin bore.
        left, right = ported_surface(loops, [(3, 1, 1, 4), (7, 1, 1, 4)])
        bore = [left]
        for dx, r in [(-2.55, 3.2), (-2.55, 2.55), (-2.28, 2.29),
                      (2.28, 2.29), (2.55, 2.55), (2.55, 3.2)]:
            row = []
            for k in range(10):
                a = -pi/2 + tau*(1-k)/10
                row.append(v(sign*(side*6.9+dx), sign*(27.1+r*cos(a)), 99.5+r*sin(a)))
            bore.append(row)
        loft(bore + [[right[(2-k) % 10] for k in range(10)]])
        face(loops[-1])

    sleeve = [circle(r, z, 32) for r, z in
              [(19.7, 152.5), (19.7, 150.7), (19.7, 144.8), (19.7, 138.9), (19.7, 137.1),
               (19.65, 136.2), (18.8, 135.7), (9.7, 135.7), (9.05, 136.3),
               (9.05, 153), (9.7, 153.7), (18.8, 153.7), (19.65, 153.2)]]
    shoulders = ported_surface(sleeve, [(0, 4, 0, 4), (16, 4, 0, 4)])
    bridge(sleeve[-1], sleeve[0])

    # Sweep a round-cornered, ribbed section up each cheek and around the arch.
    for side, foot, shoulder in zip((1, -1), ports[:2], shoulders):
        loops = [foot]
        for x, z, angle, depth, width, rib in [
                (34.0, 91.2, 0, 12.6, 14, 3.8), (33.4, 96.5, 0, 8.4, 10.1, 5.2),
                (33.1, 104, 0, 6.3, 8.9, 5.1), (32.0, 124.5, 0, 5.75, 8.4, 3.9),
                (31.7, 133.2, 5, 6.2, 8.35, 3), (30.4, 138.6, 31, 6.1, 8.35, 2.2),
                (27.2, 142.45, 59, 6.05, 8.35, 1.4), (23.3, 144.1, 81, 6.05, 8.6, 0.8),
                (20.7, 144.6, 90, 6.35, 9.5, 0.45)]:
            a = math.radians(angle)
            row = []
            for i, j in perimeter(-4, 4, 0, 4):
                t = (0, 0.24, 0.39, 0.79, 1)[abs(i)]
                u = depth*(1-j/2)*(1-0.16*t**8)
                if j == 0:
                    u += rib*(1, 0.97, 0.08, 0, 0)[abs(i)]
                y = math.copysign(width*t, i)*(1-0.12*(1-j/2)**6)
                lift = (2.8 if z < 93 else 1.4 if z < 100 else 0)*(j/2-1)
                row.append(v(side*(x+u*cos(a)), side*y, z+u*sin(a)+lift))
            loops.append(row)
        loft(loops+[shoulder])
    finish("Bonnet and yoke", 2)


def handwheel():
    start()
    directions = [pi / 2 + spoke * tau / 5 for spoke in range(5)]

    def surface(offsets, profile, opening):
        angles = [angle+math.radians(offset) for angle in directions for offset in offsets]
        rings = [[v(r*cos(a), r*sin(a), z) for a in angles] for r, z in profile]
        bridge(rings[-1], rings[0])
        return ported_surface(rings, [(i*len(offsets)+2, 2, opening, opening+4) for i in range(5)])

    hub_loops = surface(
        (-27, -13.5, 0, 13.5, 27, 31.5, 36, 40.5),
        (
            (8.94, 174.35), (9.5, 175), (18.2, 175), (19.55, 174.9), (19.8, 173.55),
            (19.8, 172.45), (19.8, 169.2), (19.8, 165.6), (19.8, 162.95), (19.8, 160.55),
            (19.65, 157.5), (18.35, 156.5), (9.5, 156.5), (8.94, 157.15),
        ),
        5,
    )
    rim_loops = surface(
        (-7.3, -3.4, 0, 3.4, 7.3, 14, 22.8, 31.6, 40.4, 49.2, 58),
        [(67.8 + 7.5*cos(i*tau/16), 175 + 7.5*sin(i*tau/16)) for i in range(16)],
        6,
    )

    section = (
        (-0.78, 0.80), (-0.43, 0.98), (0, 1), (0.43, 0.98), (0.78, 0.80),
        (0.97, 0.45), (1, 0), (0.97, -0.45), (0.78, -0.80),
        (0.43, -0.98), (0, -1), (-0.43, -0.98), (-0.78, -0.80),
        (-0.97, -0.45), (-1, 0), (-0.97, 0.45),
    )
    for angle, hub_loop, rim_loop in zip(directions, hub_loops, rim_loops):
        c, s = cos(angle), sin(angle)
        previous = hub_loop
        for radius, z, half_width, half_height in (
            (25.4, 167.2, 6.5, 3.85), (41.5, 170.25, 5.2, 3.2), (55.9, 173.2, 5.45, 3.65),
        ):
            current = [
                v(radius * c - across * half_width * s,
                  radius * s + across * half_width * c,
                  z + height * half_height)
                for across, height in section
            ]
            bridge(previous, current)
            previous = current
        bridge(previous, rim_loop)
    finish("Spoked handwheel", 2)


def hex_nut(x, y, z, height, flat, hole, angle=0):
    """Turned chamfers intersect the six flats of each nut."""
    rings = []
    a = flat/2
    for radius, h, clipped in [
            (hole+0.38, 0, False), (a*0.96, 0, False), (a*1.15, 0.6, True),
            (a*1.15, height-0.8, True), (a*0.95, height, False),
            (hole+0.44, height, False), (hole, height-0.44, False), (hole, 0.38, False)]:
        row = []
        for j in range(6):
            for deg in (-29, -17, 0, 17, 29):
                t = math.radians(deg)
                r = min(radius, a/cos(t)) if clipped else radius
                t += angle + j*pi/3
                level = h
                if clipped:
                    bevel = (r-a*0.94)*0.72
                    level = bevel if h < height/2 else height-bevel
                row.append(v(x+r*cos(t), y+r*sin(t), z+level))
        rings.append(row)
    loft(rings+rings[:1])


def thread(x, y, start_z, pitch, turns, section, n):
    """Sweep a lathe tool profile on a helix and fade both ends down to the root."""
    core = section[0][1]

    def place(u, w, h):
        return v(x+u, y+w, h)

    foot = circle(core, start_z-0.12*pitch, n, place)
    end = circle(core, start_z+turns*pitch, n, place)
    columns = []
    for j in range(n):
        t = tau*j/n
        row = [foot[j]]
        for turn in range(turns if j == 0 else turns-1):
            for offset, radius in section:
                h = pitch*(turn+j/n)+offset
                f = max(0, min(1, h/pitch*2-0.8, (turns-h/pitch)*2-0.6))
                r = core + f*(radius-core)
                row.append(v(x+r*cos(t), y+r*sin(t), start_z+h))
        columns.append(row+[end[j]])
    # Crossing the seam advances the profile by one pitch.
    m = len(section)
    for j in range(n):
        a, b = columns[j-1], columns[j]
        if j == 0:
            for i in range(m):
                face((a[0], b[i], b[i+1]))
            b = b[m:]
        if j == 1:
            for i in range(-m-1, -1):
                face((a[i], a[i+1], b[-1]))
            a = a[:-m]
        for i in range(len(a)-1):
            face((a[i], a[i+1], b[i+1], b[i]))
    return foot, end


def stud(x, y, lo, hi, eye=False):
    def ring(r, z, depth=None):
        return [v(x+r*cos(tau*i/32), y+(depth or r)*sin(tau*i/32), z) for i in range(32)]

    section = [(0, 2.56), (0.26, 2.93), (0.40, 2.93), (0.66, 2.56)]
    if eye:
        eye_rows = [ring(1.7, lo, 2), ring(2.6, 94.9, 3.8), ring(3.35, 96.6, 5.1),
                    ring(3.5, 98.5, 5.7), ring(3.5, 100.8, 5.6), ring(3.5, 102.7, 4.6),
                    ring(2.93, 104.7)]
        face(eye_rows[0])
        left, right = ported_surface(eye_rows, [(0, 6, 1, 6), (16, 6, 1, 6)])
        bore = [left]
        for dx, r in [(3.1, 2.68), (2.66, 2.18), (-2.66, 2.18), (-3.1, 2.68)]:
            row = []
            for k in range(34):
                a = -pi/2 + tau*(k-6)/34
                row.append(v(dx, y+r*cos(a), 99.5+r*sin(a)))
            bore.append(row)
        loft(bore + [[right[(12-k) % 34] for k in range(34)]])
        rows = [eye_rows[-1]]
    else:
        lower, shaft = thread(x, y, lo+0.44, 0.9, 4, section, 32)
        rows = [ring(2.25, lo), lower]
        loft(rows)
        face(rows[0])
        rows = [shaft, ring(2.93, lo+4.4)]
    upper, tip = thread(x, y, hi-3.98, 0.9, 4, section, 32)
    loft(rows+[ring(2.93, hi-4.45), upper])
    cap = ring(2.25, hi)
    bridge(tip, cap)
    face(cap)


def follower():
    # The gland plate is tangent to the central boss and the two stud bosses.
    a = math.asin((16.4-8.1)/27.1)
    rows = []
    for z, inset in [(110, 0.8), (110.8, 0), (117.5, 0), (118.3, 0.8)]:
        contour = []
        for sign in (1, -1):
            for r, y, begin, end, steps in [(16.4, 0, -a, a, 12), (8.1, 27.1, a, pi-a, 20)]:
                for i in range(steps+1):
                    t = begin + (end-begin)*i/steps
                    contour.append(v(sign*(r-inset)*cos(t), sign*(y+(r-inset)*sin(t)), z))
        loops = [contour]
        for y, r, count in [(0, 9.05, 64), (27.1, 3.2, 32), (-27.1, 3.2, 32)]:
            loops.append(circle(r+inset, z, count, lambda u, w, h: v(u, y-w, h)))
        rows.append(loops)
    for walls in zip(*rows):
        loft(walls)
    for loops in (rows[0], rows[-1]):
        points = [pt for line in loops for pt in line]
        for tri in tessellate_polygon([[pt.co for pt in line] for line in loops]):
            face(points[i] for i in tri)


def fasteners():
    start()
    for i in range(8):
        t = tau*(i+0.5)/8
        x, y = 60.5*cos(t), 60.5*sin(t)
        stud(x, y, 53.0, 96.9)
        hex_nut(x, y, 56.9, 6.8, 12.5, 3.12, t)
        hex_nut(x, y, 87.4, 6.7, 12.5, 3.12, t+pi/6)
    follower()
    lathe([(9, 102.48), (11.9, 102.48), (12.6, 103.2), (12.6, 109.85), (9, 109.85)], 64)
    for y in (-27.1, 27.1):
        stud(0, y, 94.3, 127.5, eye=True)
        hex_nut(0, y, 118.45, 6.1, 11.6, 3.12)

        def pivot(u, w, h):
            return v(h, y+u, 99.5+w)

        profile = [(2.65, -10.77), (3.08, -10.34), (3.08, -9.93), (1.86, -9.93),
                   (1.86, 9.93), (3.08, 9.93), (3.08, 10.34), (2.65, 10.77)]
        pin = [circle(r, h, 40, pivot) for r, h in profile]
        loft(pin)
        face(pin[0])
        face(pin[-1])
    finish("Packing gland and fasteners")


def stem():
    start()
    # Single-start trapezoid with 14.5-degree flanks and small root radii.
    n = 64
    section = [(0, 6.94), (0.25, 6.94), (0.37, 7.03), (0.70, 8.29),
               (0.82, 8.38), (1.83, 8.38), (1.95, 8.29), (2.28, 7.03), (2.4, 6.94)]
    foot, end = thread(0, 0, 115.8, 3.2, 24, section, n)
    low = circle(7.5, 76.28, n)
    loft([low, circle(7.95, 76.73, n), circle(7.95, 114, n), foot])
    face(low)
    high = circle(6.5, 193, n)
    bridge(end, high)
    face(high)
    lathe([(8.65, 154), (14.7, 154), (15.3, 154.5), (15.3, 155.7),
           (14.7, 156.2), (8.65, 156.2)], 80)
    lathe([(8.65, 175.3), (14.8, 175.3), (15.3, 175.75), (15.3, 176.7),
           (14.85, 177.1), (8.65, 177.1)], 80)
    hex_nut(0, 0, 177.25, 5.9, 23.3, 8.66, pi/6)
    finish("Rising threaded stem")


def export_3mf(parts, path):
    graph = bpy.context.evaluated_depsgraph_get()
    with ZipFile(path, 'w', compression=ZIP_DEFLATED, compresslevel=2) as archive:
        archive.writestr('[Content_Types].xml',
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>'
            '</Types>')
        archive.writestr('_rels/.rels',
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Target="/3D/3dmodel.model" Id="valve" '
            'Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>')
        with archive.open('3D/3dmodel.model', 'w') as stream:
            stream.write(b'<model unit="millimeter" xml:lang="en-US" '
                         b'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02"><resources>')
            for number, obj in enumerate(parts, 1):
                evaluated = obj.evaluated_get(graph)
                mesh = evaluated.to_mesh()
                mesh.calc_loop_triangles()
                stream.write(f'<object id="{number}" type="model" name="{obj.name}"><mesh><vertices>'.encode())
                stream.write(''.join('<vertex x="%.6f" y="%.6f" z="%.6f"/>' % tuple(pt.co)
                                     for pt in mesh.vertices).encode())
                stream.write(b'</vertices><triangles>')
                stream.write(''.join('<triangle v1="%d" v2="%d" v3="%d"/>' % tuple(tri.vertices)
                                     for tri in mesh.loop_triangles).encode())
                stream.write(b'</triangles></mesh></object>')
                print(obj.name, len(mesh.vertices), 'vertices,', len(mesh.loop_triangles), 'triangles')
                evaluated.to_mesh_clear()
            stream.write(b'</resources><build>')
            for number in range(1, len(parts)+1):
                stream.write(f'<item objectid="{number}"/>'.encode())
            stream.write(b'</build></model>')


if __name__ == "__main__":
    bpy.ops.wm.read_factory_settings(use_empty=True)
    for make in (body, pipe_flanges, bonnet_yoke, fasteners, stem, handwheel):
        make()
    export_3mf(list(bpy.context.collection.objects), Path(__file__).with_name("flanged_gate_valve.3mf"))
