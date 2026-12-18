"""Procedural watertight sample 3D models (millimeters, right-handed Z-up) for demos and tests."""

from __future__ import annotations

import math

MeshData = tuple[list[list[float]], list[list[int]]]


def _check_positive(val: float, name: str) -> None:
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {val}")


def _check_finite(val: float, name: str) -> None:
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {val}")


def make_box(
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
    zmin: float,
    zmax: float,
) -> MeshData:
    """Watertight axis-aligned rectangular box with outward-facing CCW triangles."""
    for v, n in (
        (xmin, "xmin"),
        (xmax, "xmax"),
        (ymin, "ymin"),
        (ymax, "ymax"),
        (zmin, "zmin"),
        (zmax, "zmax"),
    ):
        _check_finite(v, n)
    if not (xmin < xmax and ymin < ymax and zmin < zmax):
        raise ValueError("Box bounds must satisfy xmin < xmax, ymin < ymax, zmin < zmax")
    verts = [
        [xmin, ymin, zmin],
        [xmax, ymin, zmin],
        [xmax, ymax, zmin],
        [xmin, ymax, zmin],
        [xmin, ymin, zmax],
        [xmax, ymin, zmax],
        [xmax, ymax, zmax],
        [xmin, ymax, zmax],
    ]
    tris = [
        [0, 2, 1],
        [0, 3, 2],  # bottom (-Z)
        [4, 5, 6],
        [4, 6, 7],  # top (+Z)
        [0, 1, 5],
        [0, 5, 4],  # front (-Y)
        [2, 3, 7],
        [2, 7, 6],  # back (+Y)
        [1, 2, 6],
        [1, 6, 5],  # right (+X)
        [3, 0, 4],
        [3, 4, 7],  # left (-X)
    ]
    return verts, tris


def make_cylinder(
    radius: float,
    zmin: float,
    zmax: float,
    *,
    cx: float = 0.0,
    cy: float = 0.0,
    segments: int = 24,
    z_rings: tuple[float, ...] = (),
) -> MeshData:
    """Watertight vertical cylinder aligned with the Z axis (outward normals).

    Optional ``z_rings`` inserts intermediate vertex rings (useful so joint buffer zones contain vertices).
    """
    _check_positive(radius, "radius")
    _check_finite(zmin, "zmin")
    _check_finite(zmax, "zmax")
    _check_finite(cx, "cx")
    _check_finite(cy, "cy")
    if zmin >= zmax:
        raise ValueError(f"zmin ({zmin}) must be < zmax ({zmax})")
    if segments < 3:
        raise ValueError(f"segments must be >= 3, got {segments}")

    for zr in z_rings:
        _check_finite(zr, "z_rings entry")
    raw_levels = [zmin] + sorted(z for z in z_rings if zmin < z < zmax) + [zmax]
    # Deduplicate levels that collapse in f32 or repeat identical z values.
    levels: list[float] = [raw_levels[0]]
    for z in raw_levels[1:]:
        tol = 1e-6 * max(1.0, abs(z), abs(levels[-1]))
        if z - levels[-1] > tol:
            levels.append(z)
    if levels[-1] != zmax:
        levels[-1] = zmax
    n_levels = len(levels)

    verts: list[list[float]] = [[cx, cy, zmin], [cx, cy, zmax]]
    for z in levels:
        for i in range(segments):
            angle = 2.0 * math.pi * i / segments
            verts.append([cx + radius * math.cos(angle), cy + radius * math.sin(angle), z])

    tris: list[list[int]] = []
    # Bottom cap (ring 0) and top cap (ring n_levels - 1)
    top_ring = 2 + (n_levels - 1) * segments
    for i in range(segments):
        nxt = (i + 1) % segments
        tris.append([0, 2 + nxt, 2 + i])
        tris.append([1, top_ring + i, top_ring + nxt])

    # Side walls between consecutive rings
    for lv in range(n_levels - 1):
        r0 = 2 + lv * segments
        r1 = 2 + (lv + 1) * segments
        for i in range(segments):
            nxt = (i + 1) % segments
            tris.append([r0 + i, r0 + nxt, r1 + nxt])
            tris.append([r0 + i, r1 + nxt, r1 + i])

    return verts, tris


def make_hollow_cylinder(
    outer_radius: float,
    inner_radius: float,
    zmin: float,
    zmax: float,
    *,
    cx: float = 0.0,
    cy: float = 0.0,
    segments: int = 28,
) -> MeshData:
    """Watertight annular ring / hollow cylinder aligned with the Z axis."""
    _check_positive(outer_radius, "outer_radius")
    _check_positive(inner_radius, "inner_radius")
    _check_finite(zmin, "zmin")
    _check_finite(zmax, "zmax")
    _check_finite(cx, "cx")
    _check_finite(cy, "cy")
    if inner_radius >= outer_radius:
        raise ValueError("inner_radius must be < outer_radius")
    if zmin >= zmax:
        raise ValueError("zmin must be < zmax")
    if segments < 3:
        raise ValueError("segments must be >= 3")

    verts: list[list[float]] = []
    for i in range(segments):
        a = 2.0 * math.pi * i / segments
        ca, sa = math.cos(a), math.sin(a)
        verts.append([cx + outer_radius * ca, cy + outer_radius * sa, zmin])  # +0
        verts.append([cx + outer_radius * ca, cy + outer_radius * sa, zmax])  # +1
        verts.append([cx + inner_radius * ca, cy + inner_radius * sa, zmax])  # +2
        verts.append([cx + inner_radius * ca, cy + inner_radius * sa, zmin])  # +3

    tris: list[list[int]] = []
    for i in range(segments):
        nxt = (i + 1) % segments
        b = i * 4
        nb = nxt * 4
        # Outer wall
        tris.append([b, nb, nb + 1])
        tris.append([b, nb + 1, b + 1])
        # Top annular face
        tris.append([b + 1, nb + 1, nb + 2])
        tris.append([b + 1, nb + 2, b + 2])
        # Inner bore wall
        tris.append([b + 2, nb + 2, nb + 3])
        tris.append([b + 2, nb + 3, b + 3])
        # Bottom annular face
        tris.append([b + 3, nb + 3, nb])
        tris.append([b + 3, nb, b])

    return verts, tris


def make_convex_prism(
    polygon_xy: list[tuple[float, float]],
    zmin: float,
    zmax: float,
) -> MeshData:
    """Extrude a convex 2D polygon along Z from ``zmin`` to ``zmax`` (auto-normalized CCW)."""
    if len(polygon_xy) < 3:
        raise ValueError("Polygon must have at least 3 vertices")
    _check_finite(zmin, "zmin")
    _check_finite(zmax, "zmax")
    if zmin >= zmax:
        raise ValueError("zmin must be < zmax")

    for i, (x, y) in enumerate(polygon_xy):
        _check_finite(x, f"polygon_xy[{i}].x")
        _check_finite(y, f"polygon_xy[{i}].y")

    # Normalize polygon orientation to counter-clockwise (positive signed area).
    signed_area2 = 0.0
    n = len(polygon_xy)
    for i in range(n):
        x0, y0 = polygon_xy[i]
        x1, y1 = polygon_xy[(i + 1) % n]
        if math.hypot(x1 - x0, y1 - y0) <= 1e-12:
            raise ValueError(f"Polygon has duplicate adjacent vertices at index {i}")
        signed_area2 += x0 * y1 - x1 * y0
    if abs(signed_area2) <= 1e-12:
        raise ValueError("Degenerate zero-area polygon")
    pts = list(polygon_xy) if signed_area2 > 0.0 else list(reversed(polygon_xy))

    # Reject concave polygons whose centroid-fan triangulation would self-intersect.
    for i in range(n):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % n]
        x2, y2 = pts[(i + 2) % n]
        cross = (x1 - x0) * (y2 - y1) - (y1 - y0) * (x2 - x1)
        if cross < -1e-9:
            raise ValueError("make_convex_prism requires a convex 2D polygon")

    cx = sum(p[0] for p in pts) / n
    cy = sum(p[1] for p in pts) / n

    verts: list[list[float]] = [[cx, cy, zmin], [cx, cy, zmax]]
    for x, y in pts:
        verts.append([x, y, zmin])
        verts.append([x, y, zmax])

    tris: list[list[int]] = []
    for i in range(n):
        nxt = (i + 1) % n
        b0 = 2 + i * 2
        t0 = b0 + 1
        b1 = 2 + nxt * 2
        t1 = b1 + 1
        tris.append([0, b1, b0])
        tris.append([1, t0, t1])
        tris.append([b0, b1, t1])
        tris.append([b0, t1, t0])
    return verts, tris


def make_shovel(handle_length: float = 240.0) -> list[MeshData]:
    """Watertight multi-part shovel matching the project specification (blade + collar + handle + grip).

    All parts have consistent outward winding (compatible with ``backface_culling=True``).
    The three mating parts (blade, collar with z-rings at 96/104 mm, and handle with z-ring at 104 mm)
    include vertices inside the joint buffer zone ``[-12, -12, 95]..[12, 12, 112]``; the top T-grip
    sits at the end of the handle (``handle_top``).
    """
    _check_positive(handle_length, "handle_length")

    # Part 0: Tapered metal shovel blade (0..100 mm along Z) with a center-top joint vertex (0, ±7, 100)
    # Front contour in CCW order when viewed from -Y (outward normal = -Y):
    front_contour = [
        (-22.0, -5.0, 0.0),  # 0 bottom tip left
        (22.0, -5.0, 0.0),  # 1 bottom tip right
        (62.0, -7.0, 32.0),  # 2 shoulder right
        (56.0, -7.0, 100.0),  # 3 top right
        (0.0, -7.0, 100.0),  # 4 top center (inside joint zone!)
        (-56.0, -7.0, 100.0),  # 5 top left
        (-62.0, -7.0, 32.0),  # 6 shoulder left
    ]
    back_contour = [
        (-22.0, 5.0, 0.0),  # 7
        (22.0, 5.0, 0.0),  # 8
        (62.0, 8.0, 32.0),  # 9
        (56.0, 8.0, 100.0),  # 10
        (0.0, 8.0, 100.0),  # 11 top center (inside joint zone!)
        (-56.0, 8.0, 100.0),  # 12
        (-62.0, 8.0, 32.0),  # 13
    ]
    n_c = len(front_contour)
    blade_v = [list(p) for p in front_contour] + [list(p) for p in back_contour]
    blade_t: list[list[int]] = []
    # Front face (-Y outward normal): fan from vertex 4 (top center)
    # Since contour is 0->1->2->3->4->5->6 CCW from -Y:
    for i in (5, 6, 0, 1, 2):
        blade_t.append([4, i, (i + 1) % n_c])
    # Back face (+Y outward normal): reverse winding from vertex 4 + n_c
    for i in (5, 6, 0, 1, 2):
        blade_t.append([4 + n_c, ((i + 1) % n_c) + n_c, i + n_c])
    # Side walls (outward normals verified: for edge 0->1 (+X) and 0->7 (+Y),
    # [0, 7, 8] has normal (+Y) x (+X) = -Z -> exact outward bottom normal!)
    for i in range(n_c):
        j = (i + 1) % n_c
        blade_t.append([i, i + n_c, j + n_c])
        blade_t.append([i, j + n_c, j])

    # Part 1: Socket collar connecting blade to handle (82..118 mm, with z-rings at 96 and 104 mm)
    collar = make_cylinder(radius=11.0, zmin=82.0, zmax=118.0, segments=20, z_rings=(96.0, 104.0))

    # Part 2: Cylindrical wooden handle (with ring at Z=104 inside joint zone)
    handle_top = 100.0 + handle_length
    handle = make_cylinder(radius=8.0, zmin=96.0, zmax=handle_top, segments=20, z_rings=(104.0,))

    # Part 3: T-grip at the top of the handle
    grip = make_box(-34.0, 34.0, -9.0, 9.0, handle_top - 4.0, handle_top + 14.0)

    return [(blade_v, blade_t), collar, handle, grip]


def make_l_bracket() -> list[MeshData]:
    """Engineering L-bracket with base plate, vertical wall, gusset rib, and mounting bosses."""
    base = make_box(0.0, 90.0, -35.0, 35.0, 0.0, 12.0)
    wall = make_box(0.0, 14.0, -35.0, 35.0, 12.0, 85.0)
    # Triangular stiffening gusset rib (Y in -5..5) with outward normals
    rib_v = [
        [14.0, -5.0, 12.0],
        [74.0, -5.0, 12.0],
        [14.0, -5.0, 72.0],
        [14.0, 5.0, 12.0],
        [74.0, 5.0, 12.0],
        [14.0, 5.0, 72.0],
    ]
    rib_t = [
        [0, 1, 2],
        [3, 5, 4],
        [0, 3, 4],
        [0, 4, 1],
        [1, 4, 5],
        [1, 5, 2],
        [2, 5, 3],
        [2, 3, 0],
    ]
    boss1 = make_cylinder(radius=9.0, zmin=12.0, zmax=18.0, cx=58.0, cy=-18.0, segments=20)
    boss2 = make_cylinder(radius=9.0, zmin=12.0, zmax=18.0, cx=58.0, cy=18.0, segments=20)
    return [base, wall, (rib_v, rib_t), boss1, boss2]


def make_coffee_mug(segments: int = 36) -> list[MeshData]:
    """Watertight hollow cylindrical coffee mug + capped curved C-handle."""
    if segments < 6:
        raise ValueError(f"segments must be >= 6, got {segments}")
    r_out = 40.0
    r_in = 34.0
    h = 95.0
    base_thick = 7.0

    # Part 0: Hollow cup body (watertight)
    verts: list[list[float]] = [[0.0, 0.0, 0.0], [0.0, 0.0, base_thick]]
    tris: list[list[int]] = []

    for i in range(segments):
        a = 2.0 * math.pi * i / segments
        ca, sa = math.cos(a), math.sin(a)
        verts.append([r_out * ca, r_out * sa, 0.0])  # +0 outer bottom
        verts.append([r_out * ca, r_out * sa, h])  # +1 outer top
        verts.append([r_in * ca, r_in * sa, h])  # +2 inner top
        verts.append([r_in * ca, r_in * sa, base_thick])  # +3 inner bottom

    for i in range(segments):
        nxt = (i + 1) % segments
        b = 2 + i * 4
        nb = 2 + nxt * 4
        tris.append([0, nb, b])
        tris.append([b, nb, nb + 1])
        tris.append([b, nb + 1, b + 1])
        tris.append([b + 1, nb + 1, nb + 2])
        tris.append([b + 1, nb + 2, b + 2])
        tris.append([b + 2, nb + 2, nb + 3])
        tris.append([b + 2, nb + 3, b + 3])
        tris.append([1, b + 3, nb + 3])

    # Part 1: Watertight curved C-handle with capped ends embedded cleanly inside cup wall
    h_verts: list[list[float]] = []
    h_tris: list[list[int]] = []
    arc_steps = 18
    tube_steps = 12
    arc_cx, arc_cz = r_out - 2.0, h * 0.5
    arc_rx, arc_rz = 26.0, 28.0
    tube_r = 5.5

    centers: list[list[float]] = []
    for i in range(arc_steps + 1):
        t = -0.5 * math.pi + math.pi * (i / arc_steps)
        px = arc_cx + arc_rx * math.cos(t)
        pz = arc_cz + arc_rz * math.sin(t)
        centers.append([px, 0.0, pz])
        tx = -arc_rx * math.sin(t)
        tz = arc_rz * math.cos(t)
        tl = math.hypot(tx, tz)
        nx, nz = tz / tl, -tx / tl
        for j in range(tube_steps):
            phi = 2.0 * math.pi * j / tube_steps
            cp, sp = math.cos(phi), math.sin(phi)
            h_verts.append([px + tube_r * cp * nx, tube_r * sp, pz + tube_r * cp * nz])

    for i in range(arc_steps):
        for j in range(tube_steps):
            jn = (j + 1) % tube_steps
            a = i * tube_steps + j
            b = i * tube_steps + jn
            c = (i + 1) * tube_steps + j
            d = (i + 1) * tube_steps + jn
            # Outward-facing CCW winding (verified positive signed volume).
            h_tris.append([a, b, d])
            h_tris.append([a, d, c])

    # Close both tube ends with outward-facing center-cap fans (watertight!)
    start_center = len(h_verts)
    h_verts.append(centers[0])
    end_center = len(h_verts)
    h_verts.append(centers[-1])
    last_ring = arc_steps * tube_steps
    for j in range(tube_steps):
        jn = (j + 1) % tube_steps
        h_tris.append([start_center, jn, j])
        h_tris.append([end_center, last_ring + j, last_ring + jn])

    return [(verts, tris), (h_verts, h_tris)]


def make_gear(
    teeth: int = 16,
    outer_radius: float = 48.0,
    root_radius: float = 38.0,
    bore_radius: float = 12.0,
    thickness: float = 14.0,
    *,
    coplanar_bore: bool = False,
) -> list[MeshData]:
    """Watertight mechanical spur gear with press-fit annular hub preserving the center bore.

    By default (``coplanar_bore=False``), the gear body inner bore fits cleanly around the
    hub bushing (``hub_outer``) with zero coplanar overlap. Set ``coplanar_bore=True`` to
    reproduce a mismatched-segment coplanar bore for Z-fighting tests.
    """
    if teeth < 4:
        raise ValueError(f"teeth must be >= 4, got {teeth}")
    for v, n in (
        (bore_radius, "bore_radius"),
        (root_radius, "root_radius"),
        (outer_radius, "outer_radius"),
    ):
        _check_finite(v, n)
    if not (0.0 < bore_radius < root_radius < outer_radius):
        raise ValueError("Gear radii must satisfy 0 < bore_radius < root_radius < outer_radius")
    _check_positive(thickness, "thickness")

    hub_outer = min(bore_radius + 7.0, root_radius - 2.0)
    if hub_outer <= bore_radius:
        raise ValueError(
            f"root_radius ({root_radius}) must exceed bore_radius ({bore_radius}) by more than 2.0 mm"
        )
    # Press-fit seat: gear body inner wall sits 0.5 mm inside hub_outer (solid overlap, zero coplanar walls).
    gear_inner = bore_radius if coplanar_bore else (hub_outer - 0.5)
    if not coplanar_bore and gear_inner <= bore_radius:
        raise ValueError(
            f"root_radius ({root_radius}) must exceed bore_radius ({bore_radius}) by more than 2.5 mm for press-fit hub"
        )

    pts_per_tooth = 4
    total_pts = teeth * pts_per_tooth
    half_t = thickness * 0.5

    verts: list[list[float]] = []
    tris: list[list[int]] = []

    for i in range(total_pts):
        tooth_idx = i // pts_per_tooth
        sub = i % pts_per_tooth
        base_ang = 2.0 * math.pi * tooth_idx / teeth
        step = 2.0 * math.pi / teeth
        offsets = (0.0, 0.18, 0.42, 0.60)
        radii = (root_radius, outer_radius, outer_radius, root_radius)
        ang = base_ang + step * offsets[sub]
        r = radii[sub]
        ca, sa = math.cos(ang), math.sin(ang)
        verts.append([r * ca, r * sa, -half_t])
        verts.append([r * ca, r * sa, half_t])
        verts.append([gear_inner * ca, gear_inner * sa, half_t])
        verts.append([gear_inner * ca, gear_inner * sa, -half_t])

    for i in range(total_pts):
        nxt = (i + 1) % total_pts
        b = i * 4
        nb = nxt * 4
        tris.append([b, nb, nb + 1])
        tris.append([b, nb + 1, b + 1])
        tris.append([b + 1, nb + 1, nb + 2])
        tris.append([b + 1, nb + 2, b + 2])
        tris.append([b + 2, nb + 2, nb + 3])
        tris.append([b + 2, nb + 3, b + 3])
        tris.append([b + 3, nb + 3, nb])
        tris.append([b + 3, nb, b])

    hub = make_hollow_cylinder(
        outer_radius=hub_outer,
        inner_radius=bore_radius,
        zmin=-half_t - 3.0,
        zmax=half_t + 3.0,
        segments=28 if coplanar_bore else total_pts,
    )
    return [(verts, tris), hub]


def make_sphere(radius: float = 50.0, rings: int = 64, segments: int = 64) -> MeshData:
    """Watertight UV sphere with single north/south pole vertices (zero degenerate triangles)."""
    _check_positive(radius, "radius")
    if rings < 3:
        raise ValueError(f"rings must be >= 3, got {rings}")
    if segments < 3:
        raise ValueError(f"segments must be >= 3, got {segments}")

    verts: list[list[float]] = [[0.0, 0.0, radius]]  # index 0 = north pole
    for i in range(1, rings):
        theta = math.pi * i / rings
        st, ct = math.sin(theta), math.cos(theta)
        for j in range(segments):
            phi = 2.0 * math.pi * j / segments
            verts.append([radius * st * math.cos(phi), radius * st * math.sin(phi), radius * ct])
    south_pole = len(verts)
    verts.append([0.0, 0.0, -radius])

    tris: list[list[int]] = []
    # North cap fan (outward normals)
    for j in range(segments):
        jn = (j + 1) % segments
        tris.append([0, 1 + j, 1 + jn])

    # Middle latitude bands
    for i in range(rings - 2):
        r0 = 1 + i * segments
        r1 = 1 + (i + 1) * segments
        for j in range(segments):
            jn = (j + 1) % segments
            a, b = r0 + j, r0 + jn
            c, d = r1 + j, r1 + jn
            tris.append([a, c, b])
            tris.append([b, c, d])

    # South cap fan (outward normals)
    last_ring = 1 + (rings - 2) * segments
    for j in range(segments):
        jn = (j + 1) % segments
        tris.append([south_pole, last_ring + jn, last_ring + j])

    return verts, tris
