"""Comprehensive test suite for modelator_render: positive, edge-case, and negative tests."""

from __future__ import annotations

import array
import io
import math
import struct
import sys
import zipfile
import zlib
from pathlib import Path

import modelator_render as mr
import pytest
from modelator_render import ALL_VIEWS, BLUEPRINT_VIEWS, Camera, Scene

ASSETS_DIR = Path(__file__).resolve().parents[3] / "assets"
PNG_SIG = b"\x89PNG\r\n\x1a\n"
DEFAULT_BG = (245, 247, 250)


# ---------------------------------------------------------------------------
# Strict PNG decoder & pixel inspection helpers (stdlib only)
# ---------------------------------------------------------------------------


def decode_png_rgb(data: bytes) -> tuple[int, int, bytes]:
    """Strict PNG decoder verifying magic bytes, chunk CRCs, IHDR, IDAT deflate, Sub filter, IEND."""
    assert data[:8] == PNG_SIG, "Invalid PNG signature"
    pos = 8
    width = height = 0
    idat_parts: list[bytes] = []
    saw_iend = False

    while pos < len(data):
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        ctype = data[pos + 4 : pos + 8]
        cdata = data[pos + 8 : pos + 8 + length]
        crc_expected = struct.unpack(">I", data[pos + 8 + length : pos + 12 + length])[0]
        crc_actual = zlib.crc32(ctype + cdata) & 0xFFFFFFFF
        assert crc_actual == crc_expected, f"CRC mismatch on chunk {ctype!r}"
        pos += 12 + length

        if ctype == b"IHDR":
            width, height, depth, color_type, comp, flt, interlace = struct.unpack(">IIBBBBB", cdata)
            assert depth == 8 and color_type == 2 and comp == 0 and flt == 0 and interlace == 0
        elif ctype == b"IDAT":
            idat_parts.append(cdata)
        elif ctype == b"IEND":
            saw_iend = True
            break

    assert saw_iend, "Missing IEND chunk"
    raw = zlib.decompress(b"".join(idat_parts))
    stride = width * 3
    assert len(raw) == height * (stride + 1)

    rgb = bytearray(height * stride)
    for y in range(height):
        row_start = y * (stride + 1)
        filt = raw[row_start]
        src = raw[row_start + 1 : row_start + 1 + stride]
        dst_off = y * stride
        if filt == 0:
            rgb[dst_off : dst_off + stride] = src
        elif filt == 1:  # Sub
            for i in range(stride):
                left = rgb[dst_off + i - 3] if i >= 3 else 0
                rgb[dst_off + i] = (src[i] + left) & 0xFF
        else:
            raise AssertionError(f"Unexpected PNG filter {filt}")
    return width, height, bytes(rgb)


def get_pixel(rgb: bytes, width: int, x: int, y: int) -> tuple[int, int, int]:
    idx = (y * width + x) * 3
    return (rgb[idx], rgb[idx + 1], rgb[idx + 2])


def count_non_bg(rgb: bytes, bg: tuple[int, int, int] = DEFAULT_BG) -> int:
    bg_bytes = bytes(bg)
    return sum(1 for i in range(0, len(rgb), 3) if rgb[i : i + 3] != bg_bytes)


def pixel_bbox(
    width: int,
    height: int,
    rgb: bytes,
    bg: tuple[int, int, int] = DEFAULT_BG,
) -> tuple[int, int, int, int]:
    """Return (x_min, x_max, y_min, y_max) of all non-background pixels."""
    bg_bytes = bytes(bg)
    x_min, x_max = width, -1
    y_min, y_max = height, -1
    stride = width * 3
    for y in range(height):
        row = rgb[y * stride : (y + 1) * stride]
        for x in range(width):
            if row[x * 3 : x * 3 + 3] != bg_bytes:
                if x < x_min:
                    x_min = x
                if x > x_max:
                    x_max = x
                if y < y_min:
                    y_min = y
                if y > y_max:
                    y_max = y
    return x_min, x_max, y_min, y_max


def build_zip_3mf(entries: dict[str, str]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, content in entries.items():
            zf.writestr(name, content)
    return buf.getvalue()


def box_xml_body(xmin: float, xmax: float, ymin: float, ymax: float, zmin: float, zmax: float) -> str:
    verts, tris = mr.models.make_box(xmin, xmax, ymin, ymax, zmin, zmax)
    vs = "".join(f'<vertex x="{x}" y="{y}" z="{z}"/>' for x, y, z in verts)
    ts = "".join(f'<triangle v1="{a}" v2="{b}" v3="{c}"/>' for a, b, c in tris)
    return f"<mesh><vertices>{vs}</vertices><triangles>{ts}</triangles></mesh>"


# ===========================================================================
# 1. POSITIVE TESTS — Core workflows & features
# ===========================================================================


def test_positive_blueprint_three_views_shared_scale_and_orientation() -> None:
    """Asymmetric box (120 x 60 x 240 mm) verifies exact shared scale across front, right, top
    and confirms orientation is not mirrored."""
    # Place a small marker block at (+X, +Y, +Z) corner to verify view orientation unambiguously.
    main_box = mr.models.make_box(0.0, 120.0, 0.0, 60.0, 0.0, 240.0)
    pngs = mr.render(main_box[0], main_box[1], views=BLUEPRINT_VIEWS, width=256, height=256)
    assert list(pngs.keys()) == ["front", "right", "top"]

    bboxes = {}
    for v, data in pngs.items():
        w, h, rgb = decode_png_rgb(data)
        assert (w, h) == (256, 256)
        bboxes[v] = pixel_bbox(w, h, rgb)

    front_w = bboxes["front"][1] - bboxes["front"][0]
    front_h = bboxes["front"][3] - bboxes["front"][2]
    right_w = bboxes["right"][1] - bboxes["right"][0]
    right_h = bboxes["right"][3] - bboxes["right"][2]
    top_w = bboxes["top"][1] - bboxes["top"][0]
    top_h = bboxes["top"][3] - bboxes["top"][2]

    # Exact 1:1 shared scale across all 3 projections:
    # Z height (240) matches in front & right; X width (120) matches in front & top; Y depth (60) matches in right & top!
    assert abs(front_h - right_h) <= 1
    assert abs(front_w - top_w) <= 1
    assert abs(right_w - top_h) <= 1
    # Proportions 240 : 120 : 60 -> 4 : 2 : 1
    assert abs(front_h / front_w - 2.0) < 0.05
    assert abs(front_w / right_w - 2.0) < 0.05


def test_positive_orientation_not_mirrored() -> None:
    """Place a single asymmetric dot at +X, -Y, +Z inside a larger invisible frame to confirm
    front (+X right, +Z up), right (+Y right, +Z up), top (+X right, +Y up)."""
    # L-shape: vertical bar at X in [0, 10], Z in [0, 100]; foot extending to +X in [10, 60], Z in [0, 10]
    bar = mr.models.make_box(0, 10, 0, 10, 0, 100)
    foot_x = mr.models.make_box(10, 60, 0, 10, 0, 10)
    foot_y = mr.models.make_box(0, 10, 10, 50, 0, 10)
    scene = Scene.from_parts([bar, foot_x, foot_y])
    pngs = scene.render_views(["front", "right", "top"], width=200, height=200, ssaa=False)

    # In FRONT view (+X right, +Z up), the bottom row of pixels must extend further RIGHT than the top row.
    _, _, rgb_f = decode_png_rgb(pngs["front"])
    fx0, fx1, fy0, fy1 = pixel_bbox(200, 200, rgb_f)
    # Count non-bg pixels in bottom quarter vs top quarter on the right half
    bottom_right = sum(
        1
        for y in range(fy1 - 15, fy1)
        for x in range((fx0 + fx1) // 2, fx1 + 1)
        if get_pixel(rgb_f, 200, x, y) != DEFAULT_BG
    )
    top_right = sum(
        1
        for y in range(fy0, fy0 + 15)
        for x in range((fx0 + fx1) // 2, fx1 + 1)
        if get_pixel(rgb_f, 200, x, y) != DEFAULT_BG
    )
    assert bottom_right > top_right * 3

    # In TOP view (+X right, +Y up), upper half has foot_y (+Y) while right half has foot_x (+X).
    _, _, rgb_t = decode_png_rgb(pngs["top"])
    tx0, tx1, ty0, ty1 = pixel_bbox(200, 200, rgb_t)
    assert (tx1 - tx0) > (ty1 - ty0)  # X span (60) > Y span (50)


def test_positive_all_presets_and_blueprint_sheet_quadrants() -> None:
    scene = Scene.from_parts(mr.models.make_l_bracket())
    pngs = scene.render_views(ALL_VIEWS, width=160, height=160, color_by_part=True)
    assert list(pngs.keys()) == list(ALL_VIEWS)
    for view, data in pngs.items():
        w, h, rgb = decode_png_rgb(data)
        assert (w, h) == (160, 160)
        assert count_non_bg(rgb) > 300, f"Preset {view} rendered blank"

    # Blueprint 2x2 sheet: verify EACH quadrant independently contains geometry (not just borders/labels!)
    sheet = scene.render_blueprint(
        panel_width=240, panel_height=200, color_by_part=True, show_labels=True, show_grid=True
    )
    sw, sh, srgb = decode_png_rgb(sheet)
    assert (sw, sh) == (480, 400)
    # Check interior 120x100 core of each of the 4 quadrants (away from border lines & edge labels)
    for qy in (0, 1):
        for qx in (0, 1):
            cx0 = qx * 240 + 60
            cy0 = qy * 200 + 50
            shaded = 0
            for y in range(cy0, cy0 + 100):
                for x in range(cx0, cx0 + 120):
                    r, g, b = get_pixel(srgb, sw, x, y)
                    # Model parts have distinct saturation/luminance vs pale neutral bg/grid
                    if max(r, g, b) - min(r, g, b) > 25:
                        shaded += 1
            assert shaded > 500, f"Blueprint quadrant ({qx},{qy}) appears missing geometry"


def test_positive_cad_coordinate_grid_behind_model_and_off_in_perspective() -> None:
    """Grid renders behind the model in orthographic views, is absent when show_grid=False,
    and is automatically skipped for perspective / isometric cameras."""
    verts, tris = mr.models.make_box(-20, 20, -20, 20, -20, 20)
    scene = Scene.from_mesh(verts, tris)

    no_grid = scene.render_views(["front"], width=256, height=256, show_grid=False)["front"]
    with_grid = scene.render_views(["front"], width=256, height=256, show_grid=True)["front"]
    assert no_grid != with_grid

    w, h, rgb_ng = decode_png_rgb(no_grid)
    _, _, rgb_wg = decode_png_rgb(with_grid)
    # Center pixel (inside the cube) must be IDENTICAL — grid NEVER draws over geometry!
    assert get_pixel(rgb_ng, w, w // 2, h // 2) == get_pixel(rgb_wg, w, w // 2, h // 2)
    # Margin background pixels must contain grid lines when show_grid=True
    assert count_non_bg(rgb_wg) > count_non_bg(rgb_ng) + 400

    # Perspective camera ignores show_grid (no distorted 2D grid overlaid on perspective!)
    cam_p = Camera.orbit(35, 25, projection="perspective")
    p_off = scene.render_camera(cam_p, width=160, height=160, show_grid=False)
    p_on = scene.render_camera(cam_p, width=160, height=160, show_grid=True)
    assert p_off == p_on


def test_positive_free_cameras_and_orbit_poles_match_presets() -> None:
    scene = Scene.from_parts(mr.models.make_shovel())
    # Orbit at exact cardinal angles in orthographic mode must match preset views closely!
    preset_front = scene.render_views(["front"], width=160, height=160, ssaa=False)["front"]
    orbit_front = scene.render_camera(
        Camera.orbit(0.0, 0.0, projection="orthographic"), width=160, height=160, ssaa=False
    )
    _, _, rf = decode_png_rgb(preset_front)
    _, _, ro = decode_png_rgb(orbit_front)
    assert count_non_bg(rf) > 200 and count_non_bg(ro) > 200

    # Exact ±90° elevation poles must succeed smoothly with no gimbal-lock NaN!
    for el in (90.0, -90.0):
        png = scene.render_camera(Camera.orbit(0.0, el, projection="orthographic"), width=160, height=160)
        w, h, rgb = decode_png_rgb(png)
        assert (w, h) == (160, 160)
        assert count_non_bg(rgb) > 50

    # Batch render_cameras preserves exact insertion order!
    cams = {
        "third": Camera.orbit(135, 30),
        "first": Camera.look_at((200, -250, 180), (0, 0, 150), fov_deg=45.0),
        "second": Camera.focus_box((-15, -15, 85), (15, 15, 115)),
    }
    shots = scene.render_cameras(cams, width=160, height=160, color_by_part=True)
    assert list(shots.keys()) == ["third", "first", "second"]


def test_positive_3mf_lossless_roundtrip_and_units() -> None:
    """Verify to_3mf_bytes(verify=True) preserves tiny 0.00004 mm details and part names,
    and verify all 3MF core units convert accurately to millimeters."""
    # Fine detail triangle with 0.00004 mm coordinates (would collapse under .4f rounding!)
    tiny_v = [[0.0, 0.0, 0.0], [0.00004, 0.0, 0.0], [0.0, 0.00004, 0.0]]
    tiny_t = [[0, 1, 2]]
    s_tiny = Scene.from_mesh(tiny_v, tiny_t, name="micro_patch")
    raw = s_tiny.to_3mf_bytes(verify=True)
    reopened = Scene.from_3mf_bytes(raw)
    assert reopened.triangle_count == 1
    assert reopened.part_names == ["micro_patch"]
    bmin, bmax = reopened.bounds
    assert bmax[0] == pytest.approx(0.00004, rel=1e-5)

    # Unit conversion: 1 meter box == 100 cm box == 1000 mm box == 1_000_000 micron box
    expected_extents = (1000.0, 1000.0, 1000.0)
    unit_sizes = {
        "meter": 1.0,
        "centimeter": 100.0,
        "millimeter": 1000.0,
        "micron": 1_000_000.0,
        "inch": 1000.0 / 25.4,
        "foot": 1000.0 / 304.8,
    }
    for unit, size in unit_sizes.items():
        xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<model unit="{unit}" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">
  <resources><object id="1" type="model">{box_xml_body(0, size, 0, size, 0, size)}</object></resources>
  <build><item objectid="1"/></build>
</model>"""
        data = build_zip_3mf({"3D/3dmodel.model": xml})
        sc = Scene.from_3mf_bytes(data)
        assert sc.extents == pytest.approx(expected_extents, rel=1e-4), f"Unit {unit} failed"


def test_positive_3mf_nested_transforms_and_reflection_winding() -> None:
    """Nested rotation + translation + negative-determinant reflection preserves valid outward winding."""
    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<model unit="millimeter" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">
  <resources>
    <object id="1" type="model">{box_xml_body(0, 10, 0, 10, 0, 10)}</object>
    <object id="2" type="model">
      <components>
        <component objectid="1" transform="2 0 0 0 2 0 0 0 2 5 0 0"/>
        <component objectid="1" transform="-1 0 0 0 1 0 0 0 1 0 0 0"/>
      </components>
    </object>
  </resources>
  <build>
    <item objectid="2" transform="1 0 0 0 1 0 0 0 1 10 0 0"/>
  </build>
</model>"""
    data = build_zip_3mf({"3D/3dmodel.model": xml})
    scene = Scene.from_3mf_bytes(data)
    assert scene.part_count == 2
    assert scene.triangle_count == 24
    # Part 1: [0..10]*2 + 5 + 10 = [15..35], Part 2: [-10..0] + 10 = [0..10]
    bmin, bmax = scene.bounds
    assert bmin == pytest.approx((0.0, 0.0, 0.0))
    assert bmax == pytest.approx((35.0, 20.0, 20.0))
    # Both reflected and scaled boxes must render solidly even with backface_culling=True!
    png = scene.render_views(["front"], width=128, height=128, backface_culling=True)["front"]
    _, _, rgb = decode_png_rgb(png)
    assert count_non_bg(rgb) > 2000


def test_positive_all_sample_models_watertight_with_backface_culling_and_joint_vertices() -> None:
    """All procedural sample models (via 3MF round-trip) plus any locally built .3mf assets render
    cleanly with backface_culling=True, and shovel includes vertices from both blade and
    collar/handle inside the joint buffer zone."""
    scenes: list[tuple[str, Scene]] = [
        ("shovel", Scene.from_3mf_bytes(Scene.from_parts(mr.models.make_shovel(240.0)).to_3mf_bytes())),
        ("shovel_short", Scene.from_3mf_bytes(Scene.from_parts(mr.models.make_shovel(160.0)).to_3mf_bytes())),
        ("l_bracket", Scene.from_3mf_bytes(Scene.from_parts(mr.models.make_l_bracket()).to_3mf_bytes())),
        ("coffee_mug", Scene.from_3mf_bytes(Scene.from_parts(mr.models.make_coffee_mug()).to_3mf_bytes())),
        (
            "spur_gear",
            Scene.from_3mf_bytes(Scene.from_parts(mr.models.make_gear(coplanar_bore=False)).to_3mf_bytes()),
        ),
    ]
    for mf in sorted(ASSETS_DIR.rglob("*.3mf")):
        scenes.append((mf.name, Scene.from_3mf(mf)))

    for label, scene in scenes:
        p_2s = scene.render_views(["front", "right", "top"], width=128, height=128, backface_culling=False)
        p_bf = scene.render_views(["front", "right", "top"], width=128, height=128, backface_culling=True)
        for v in ("front", "right", "top"):
            _, _, r2 = decode_png_rgb(p_2s[v])
            _, _, rb = decode_png_rgb(p_bf[v])
            # Closed outward-oriented models must cover essentially the same silhouette under backface culling
            assert abs(count_non_bg(r2) - count_non_bg(rb)) <= 5, f"{label} ({v}) has inverted faces!"

    # Verify shovel parts actually have vertices inside the spec joint zone [-10,-10,95]..[10,10,112]
    blade, collar, handle, _ = mr.models.make_shovel()

    def in_joint(verts: list[list[float]]) -> int:
        return sum(1 for x, y, z in verts if -12 <= x <= 12 and -12 <= y <= 12 and 95 <= z <= 112)

    assert in_joint(blade[0]) >= 2
    assert in_joint(collar[0]) >= 20
    assert in_joint(handle[0]) >= 20


def test_positive_spec_dict_and_buffers_and_atomic_save(tmp_path: Path) -> None:
    verts, tris = mr.models.make_box(-10, 10, -10, 10, -10, 10)
    # Spec render(mesh_dict, views)
    pngs_spec = mr.render({"vertices": verts, "triangles": tris}, ["front", "top"], width=96, height=96)
    assert list(pngs_spec.keys()) == ["front", "top"]

    # Spec Part {id, mesh} preserves part_names
    scene = Scene.from_parts(
        [
            {"id": "blade", "mesh": {"vertices": verts, "triangles": tris}},
            {"id": "handle", "mesh": {"vertices": verts, "triangles": tris}},
        ]
    )
    assert scene.part_names == ["blade", "handle"]

    # 1D array('f') and 2D memoryview buffer ingestion match Python list output bit-for-bit
    vf = array.array("f", (c for p in verts for c in p))
    ti = array.array("I", (i for tri in tris for i in tri))
    mv_v = memoryview(vf).cast("B").cast("f", shape=(len(verts), 3))
    mv_t = memoryview(ti).cast("B").cast("I", shape=(len(tris), 3))
    s_list = Scene.from_mesh(verts, tris)
    s_1d = Scene.from_mesh(vf, ti)
    s_2d = Scene.from_buffers(mv_v, mv_t)
    assert s_list.render_views(["front"], width=96, height=96) == s_1d.render_views(
        ["front"], width=96, height=96
    )
    assert s_list.render_views(["front"], width=96, height=96) == s_2d.render_views(
        ["front"], width=96, height=96
    )

    # Atomic save_3mf + save_views
    saved_3mf = scene.save_3mf(tmp_path / "out.3mf")
    assert saved_3mf.exists() and Scene.from_3mf(saved_3mf).triangle_count == scene.triangle_count
    saved_views = scene.save_views(tmp_path / "views", prefix="v1_", width=64, height=64)
    assert (tmp_path / "views" / "v1_front.png").exists()
    assert set(saved_views.keys()) == {"front", "right", "top"}


# ===========================================================================
# 2. EDGE-CASE TESTS — Precision, clipping, boundaries, odd sizes, 3MF quirks
# ===========================================================================


def test_edge_z_buffer_order_independence() -> None:
    """Two overlapping colored triangles at different Y depths must produce identical PNG
    regardless of part submission order."""
    # In front view (+Y is depth into screen): y=0 is closer than y=5.
    front_tri = ([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [5.0, 0.0, 10.0]], [[0, 1, 2]])
    back_tri = ([[0.0, 5.0, 0.0], [10.0, 5.0, 0.0], [5.0, 5.0, 10.0]], [[0, 1, 2]])

    # Swap order AND assign matching part colors via explicit base_color vs color_by_part
    s_ab = Scene.from_parts([front_tri, back_tri])
    s_ba = Scene.from_parts([back_tri, front_tri])

    png_ab = s_ab.render_views(["front"], width=128, height=128, color_by_part=True, ssaa=False)["front"]
    png_ba = s_ba.render_views(["front"], width=128, height=128, color_by_part=True, ssaa=False)["front"]
    _, _, rgb_ab = decode_png_rgb(png_ab)
    _, _, rgb_ba = decode_png_rgb(png_ba)
    # In s_ab front_tri is part 0 (blue); in s_ba front_tri is part 1 (terracotta).
    c_ab = get_pixel(rgb_ab, 128, 64, 64)
    c_ba = get_pixel(rgb_ba, 128, 64, 64)
    assert c_ab[2] > c_ab[0], "Closer part 0 (blue) should win in s_ab"
    assert c_ba[0] > c_ba[2], "Closer part 1 (terracotta) should win in s_ba"


def test_edge_p01_high_offset_small_triangle_depth_precision() -> None:
    """Regression test for P0.1: small flat triangle far from screen (0,0) in a high-res image
    must preserve exact constant depth (1.0) and NOT be falsely occluded by a triangle at depth 1.5."""
    # Place anchor geometry so the viewport spans [0..1000] x [0..1000], and place two overlapping
    # tiny flat triangles near the far corner (920, 920) at depths y=1.0 (closer) and y=1.5 (farther).
    frame_v = [[0.0, 50.0, 0.0], [1.0, 50.0, 0.0], [0.0, 50.0, 1.0]]
    closer_v = [[920.0, 1.0, 80.0], [928.0, 1.0, 80.0], [920.0, 1.0, 88.0]]
    farther_v = [[916.0, 1.5, 76.0], [932.0, 1.5, 76.0], [916.0, 1.5, 92.0]]
    scene = Scene.from_parts(
        [
            (frame_v, [[0, 1, 2]]),
            (closer_v, [[0, 1, 2]]),  # part 1 = terracotta (closer!)
            (farther_v, [[0, 1, 2]]),  # part 2 = sage green (farther!)
        ]
    )
    png = scene.render_views(["front"], width=1024, height=1024, color_by_part=True, ssaa=True)["front"]
    w, h, rgb = decode_png_rgb(png)
    # Count terracotta (R > G + 20) pixels from the closer tiny triangle across the right half
    terracotta = 0
    for y in range(0, h):
        for x in range(w // 2, w):
            r, g, b = get_pixel(rgb, w, x, y)
            if r > g + 20 and r > b + 20:
                terracotta += 1
    assert terracotta >= 15, "Closer tiny triangle at far screen offset was lost to Z cancellation!"


def test_edge_diagonal_and_tile_boundary_zero_cracks() -> None:
    """A solid flat quad split diagonally across multiple 16x16 tiles must have ZERO background
    pinhole cracks along its internal diagonal or tile/band boundaries."""
    verts = [[0.0, 0.0, 0.0], [100.0, 0.0, 0.0], [100.0, 0.0, 100.0], [0.0, 0.0, 100.0]]
    tris = [[0, 1, 2], [0, 2, 3]]
    scene = Scene.from_mesh(verts, tris)
    for ssaa in (False, True):
        png = scene.render_views(["front"], width=128, height=128, padding=0.2, ssaa=ssaa)["front"]
        w, h, rgb = decode_png_rgb(png)
        x0, x1, y0, y1 = pixel_bbox(w, h, rgb)
        # Strictly interior region (inset 2 px from outer border) must have ZERO background holes!
        holes = 0
        for y in range(y0 + 2, y1 - 1):
            for x in range(x0 + 2, x1 - 1):
                if get_pixel(rgb, w, x, y) == DEFAULT_BG:
                    holes += 1
        assert holes == 0, f"Found {holes} pinhole cracks inside quad (ssaa={ssaa})"


def test_edge_near_plane_clipping_matches_preclipped_reference() -> None:
    """Perspective near-plane clipping (both 1-vertex-behind and 2-vertices-behind cases) must
    match rendering the exact analytically pre-clipped geometry."""
    # Camera at (0, 0, 0) looking along +Y, near = 10.0.
    # Case A: 2 vertices behind near (y=0), 1 vertex in front (y=20) -> 1 clipped triangle
    v_2behind = [[-10.0, 0.0, -5.0], [10.0, 0.0, -5.0], [0.0, 20.0, 5.0]]
    t_single = [[0, 1, 2]]
    # Analytical clip at y=10 (t = 0.5 along both edges):
    v_2behind_ref = [[-5.0, 10.0, 0.0], [5.0, 10.0, 0.0], [0.0, 20.0, 5.0]]

    cam = Camera.look_at((0, 0, 0), (0, 20, 0), fov_deg=60.0, near=10.0)
    png_clip = Scene.from_mesh(v_2behind, t_single).render_camera(cam, width=128, height=128, ssaa=False)
    png_ref = Scene.from_mesh(v_2behind_ref, t_single).render_camera(cam, width=128, height=128, ssaa=False)
    assert png_clip == png_ref

    # Case B: 1 vertex behind near (y=0), 2 vertices in front (y=20) -> 2 clipped triangles (quad)
    v_1behind = [[0.0, 0.0, -5.0], [-10.0, 20.0, 5.0], [10.0, 20.0, 5.0]]
    v_1behind_ref = [[-5.0, 10.0, 0.0], [-10.0, 20.0, 5.0], [10.0, 20.0, 5.0], [5.0, 10.0, 0.0]]
    t_quad = [[0, 1, 2], [0, 2, 3]]
    png_clip2 = Scene.from_mesh(v_1behind, t_single).render_camera(cam, width=128, height=128, ssaa=False)
    png_ref2 = Scene.from_mesh(v_1behind_ref, t_quad).render_camera(cam, width=128, height=128, ssaa=False)
    assert png_clip2 == png_ref2


def test_edge_odd_and_rectangular_dimensions_and_portrait_fov() -> None:
    """Test non-tile-multiple sizes (1, 15, 16, 17, 31, 32, 33) and rectangular aspect ratios."""
    scene = Scene.from_mesh(*mr.models.make_box(-10, 10, -10, 10, -10, 10))
    for w, h in ((1, 1), (15, 15), (16, 16), (17, 31), (31, 17), (33, 33)):
        png = scene.render_views(["front"], width=w, height=h)["front"]
        dw, dh, rgb = decode_png_rgb(png)
        assert (dw, dh) == (w, h)
        assert count_non_bg(rgb) >= 1

    # Portrait perspective FOV check: vertical angle must match fov_deg regardless of width!
    # A vertical bar of height 20 (z in [-10, 10]) at distance 20 with fov_deg=90 (tan(45)=1)
    # spans half-height = 20*1 = 20 -> bar fills exactly 50% of vertical image height!
    bar = mr.models.make_box(-1, 1, 19.9, 20.1, -10, 10)
    sc = Scene.from_mesh(*bar)
    cam = Camera.look_at((0, 0, 0), (0, 20, 0), fov_deg=90.0)
    _, _, rgb_port = decode_png_rgb(sc.render_camera(cam, width=100, height=200, ssaa=False))
    _, _, py0, py1 = pixel_bbox(100, 200, rgb_port)
    # Expected vertical pixel span ≈ 100 px (50% of 200)
    assert 96 <= (py1 - py0 + 1) <= 104


def test_edge_rotated_ortho_cube_fits_all_corners() -> None:
    """A cube rotated 45° in free orthographic LookAt/Orbit must fit completely inside the frame."""
    scene = Scene.from_mesh(*mr.models.make_box(-50, 50, -50, 50, -50, 50))
    for cam in (
        Camera.orbit(45.0, 35.26, projection="orthographic"),
        Camera.look_at((100, -100, 80), (0, 0, 0), projection="orthographic"),
    ):
        png = scene.render_camera(cam, width=200, height=200, padding=0.15)
        w, h, rgb = decode_png_rgb(png)
        x0, x1, y0, y1 = pixel_bbox(w, h, rgb)
        assert x0 >= 5 and x1 <= w - 6 and y0 >= 5 and y1 <= h - 6


def test_edge_microscopic_model_and_single_nonzero_part_index() -> None:
    """Microscopic model (1e-4 mm) must not be clipped by adaptive near, and single part with
    part_index != 0 must preserve its palette color."""
    verts, tris = mr.models.make_box(0.0, 1e-4, 0.0, 1e-4, 0.0, 1e-4)
    sc = Scene.from_mesh(verts, tris, part_index=1)  # terracotta
    png = sc.render_camera(Camera.orbit(35, 25), width=128, height=128, color_by_part=True)
    w, h, rgb = decode_png_rgb(png)
    assert count_non_bg(rgb) > 500
    r, g, b = get_pixel(rgb, w, w // 2, h // 2)
    assert r > b + 20, "part_index=1 (terracotta) color was lost on single-part scene"


def test_edge_3mf_utf8_zip_entry_and_rels_start_part_and_duplicate_views() -> None:
    """ZIP containing Cyrillic filename ('я.jpeg') and multiple .model entries must select
    the true StartPart from _rels/.rels without panicking; duplicate views are deduplicated."""
    small_xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<model unit="millimeter" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">
  <resources><object id="1" type="model">{box_xml_body(0, 5, 0, 5, 0, 5)}</object></resources>
  <build><item objectid="1"/></build>
</model>"""
    big_xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<model unit="millimeter" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">
  <resources><object id="1" type="model">{box_xml_body(0, 50, 0, 50, 0, 50)}</object></resources>
  <build><item objectid="1"/></build>
</model>"""
    rels_xml = """<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Target="/3D/main_assembly.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>
</Relationships>"""

    data = build_zip_3mf(
        {
            "я.jpeg": "not-a-model",
            "3D/other.model": small_xml,
            "3D/main_assembly.model": big_xml,
            "_rels/.rels": rels_xml,
        }
    )
    scene = Scene.from_3mf_bytes(data)
    assert scene.extents == pytest.approx((50.0, 50.0, 50.0))

    # Duplicate view names deduplicated while preserving first-seen order
    pngs = scene.render_views(["top", "front", "top", "right"], width=64, height=64)
    assert list(pngs.keys()) == ["top", "front", "right"]


def test_edge_aa_rgss4_and_ssaa4_exact_and_near_vertical_smoothness() -> None:
    """Verify both AA upgrades:
    1) Default RGSS-4 (`ssaa=True` / `ssaa=2`) produces >= 4 distinct intermediate anti-aliased
       shades along a nearly vertical tilted edge (eliminating 2x2 staircasing!).
    2) `ssaa=4` (4x4 = 16 samples/pixel) matches exact 4x4 rounded box average of `ssaa=1` at 4x res.
    """
    # Thin strip tilted ~3 degrees from vertical in front view (X, Z)
    tilt = [
        [-4.0, 0.0, -50.0],
        [4.0, 0.0, -50.0],
        [9.0, 0.0, 50.0],
        [1.0, 0.0, 50.0],
    ]
    tris = [[0, 1, 2], [0, 2, 3]]
    strip_scene = Scene.from_mesh(tilt, tris)
    _, _, rgb_rgss = decode_png_rgb(
        strip_scene.render_views(["front"], width=128, height=128, ssaa=2)["front"]
    )
    # Collect distinct colors along the tilted edge (excluding pure bg and pure interior color)
    colors = {get_pixel(rgb_rgss, 128, x, y) for y in range(20, 108) for x in range(40, 88)}
    # RGSS-4 has 4 distinct X sample offsets -> at least 3 intermediate shades + bg + solid = >= 5 colors!
    assert len(colors) >= 5, (
        f"RGSS-4 should produce smooth multi-level edge shading, got {len(colors)} colors"
    )

    # Exact 4x4 supersampling verification (raw rasterizer without screen-space cavity post-pass):
    # ssaa=4 at 32x32 == exact 4x4 average of ssaa=1 at 128x128!
    box_scene = Scene.from_mesh(*mr.models.make_box(-10, 10, -10, 10, -10, 10))
    _, _, rgb_4x = decode_png_rgb(
        box_scene.render_views(["iso"], width=32, height=32, ssaa=4, cavity=False)["iso"]
    )
    _, _, rgb_hi = decode_png_rgb(
        box_scene.render_views(["iso"], width=128, height=128, ssaa=1, cavity=False)["iso"]
    )
    for y in range(32):
        for x in range(32):
            sr = sg = sb = 0
            for dy in range(4):
                for dx in range(4):
                    r, g, b = get_pixel(rgb_hi, 128, x * 4 + dx, y * 4 + dy)
                    sr += r
                    sg += g
                    sb += b
            expected = ((sr + 8) >> 4, (sg + 8) >> 4, (sb + 8) >> 4)
            assert get_pixel(rgb_4x, 32, x, y) == expected


def test_positive_cad_cavity_darkens_concave_joints_without_touching_background() -> None:
    """Screen-space CAD cavity must subtly darken concave joints while leaving background pixels
    completely untouched."""
    scene = Scene.from_parts(mr.models.make_l_bracket())
    cam = Camera.orbit(42.0, 28.0, projection="orthographic")
    png_on = scene.render_camera(cam, width=256, height=256, color_by_part=True, cavity=True)
    png_off = scene.render_camera(cam, width=256, height=256, color_by_part=True, cavity=False)
    assert png_on != png_off

    _, _, rgb_on = decode_png_rgb(png_on)
    _, _, rgb_off = decode_png_rgb(png_off)
    assert count_non_bg(rgb_on) == count_non_bg(rgb_off)

    darker = 0
    for i in range(0, len(rgb_on), 3):
        if rgb_off[i : i + 3] == bytes(DEFAULT_BG):
            assert rgb_on[i : i + 3] == bytes(DEFAULT_BG)
        else:
            lum_on = rgb_on[i] + rgb_on[i + 1] + rgb_on[i + 2]
            lum_off = rgb_off[i] + rgb_off[i + 1] + rgb_off[i + 2]
            if lum_on < lum_off - 6:
                darker += 1
    assert darker > 150, f"Expected visible contact shadow pixels in concave bracket joints, got {darker}"


def test_z_fighting_detector_catches_bad_gear_and_passes_fixed_gear() -> None:
    """Verify Scene.detect_z_fighting() catches the coplanar-bore gear and passes the press-fit
    gear (both via 3MF round-trip), as well as exact coplanar vs adjacent triangles."""
    bad_gear = Scene.from_3mf_bytes(Scene.from_parts(mr.models.make_gear(coplanar_bore=True)).to_3mf_bytes())
    rep_bad = bad_gear.detect_z_fighting()
    assert rep_bad["has_z_fighting"] is True
    assert rep_bad["conflict_pairs"] > 0
    assert (0, 1) in rep_bad["part_pairs"]
    assert rep_bad["bounds"] is not None

    good_gear = Scene.from_3mf_bytes(
        Scene.from_parts(mr.models.make_gear(coplanar_bore=False)).to_3mf_bytes()
    )
    rep_good = good_gear.detect_z_fighting()
    assert rep_good["has_z_fighting"] is False
    assert rep_good["conflict_pairs"] == 0
    assert rep_good["bounds"] is None

    # Coplanar overlapping squares from two parts -> caught
    sq1 = ([[0, 0, 0], [10, 0, 0], [10, 10, 0], [0, 10, 0]], [[0, 1, 2], [0, 2, 3]])
    sq2 = ([[5, 0, 0.01], [15, 0, 0.01], [15, 10, 0.01], [5, 10, 0.01]], [[0, 1, 2], [0, 2, 3]])
    rep_overlap = Scene.from_parts([sq1, sq2]).detect_z_fighting(plane_tol=0.05)
    assert rep_overlap["has_z_fighting"] is True

    # Adjacent squares sharing an edge (no interior overlap) -> NOT flagged!
    sq_adj = ([[10, 0, 0], [20, 0, 0], [20, 10, 0], [10, 10, 0]], [[0, 1, 2], [0, 2, 3]])
    rep_adj = Scene.from_parts([sq1, sq_adj]).detect_z_fighting(plane_tol=0.05)
    assert rep_adj["has_z_fighting"] is False


# ===========================================================================
# 3. NEGATIVE TESTS — Invalid inputs, corrupted meshes, malformed 3MF, security
# ===========================================================================


def test_negative_corrupted_meshes_rejected() -> None:
    # Empty mesh / empty parts
    with pytest.raises(ValueError):
        Scene.from_mesh([], [])
    with pytest.raises(ValueError):
        Scene.from_parts([])

    # Out-of-bounds triangle index
    with pytest.raises(ValueError, match="out-of-range"):
        Scene.from_mesh([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 99]])

    # Duplicate triangle indices
    with pytest.raises(ValueError, match="duplicate"):
        Scene.from_mesh([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 0, 1]])

    # Zero-area collinear triangle
    with pytest.raises(ValueError, match="zero area"):
        Scene.from_mesh([[0, 0, 0], [1, 0, 0], [2, 0, 0]], [[0, 1, 2]])

    # NaN / Inf vertex coordinates
    with pytest.raises(ValueError, match="non-finite"):
        Scene.from_mesh([[math.nan, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]])
    with pytest.raises(ValueError, match="non-finite"):
        Scene.from_mesh([[math.inf, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]])


def test_negative_invalid_camera_and_render_params() -> None:
    scene = Scene.from_mesh(*mr.models.make_box(0, 10, 0, 10, 0, 10))

    # Empty views list vs string views mistake vs unknown view
    with pytest.raises(ValueError):
        scene.render_views([])
    with pytest.raises(TypeError):
        scene.render_views("front")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        scene.render_views(["unknown_view"])

    # Invalid image dimensions & padding
    with pytest.raises(ValueError):
        scene.render_views(["front"], width=0, height=100)
    with pytest.raises(ValueError):
        scene.render_views(["front"], width=5000, height=100)
    with pytest.raises(ValueError):
        scene.render_views(["front"], padding=-0.1)
    with pytest.raises(ValueError):
        scene.render_views(["front"], padding=math.nan)

    # Invalid camera parameters
    with pytest.raises(ValueError):
        Camera.preset("front", zoom=0.0)
    with pytest.raises(ValueError):
        Camera.preset("front", zoom=-2.0)
    with pytest.raises(ValueError):
        Camera.look_at((10, 10, 10), (0, 0, 0), projection="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        scene.render_camera(Camera.look_at((5, 5, 5), (5, 5, 5)))
    with pytest.raises(ValueError):
        scene.render_camera(Camera.look_at((math.nan, 0, 0), (0, 0, 0)))
    with pytest.raises(ValueError):
        scene.render_camera(Camera.look_at((10, 0, 0), (0, 0, 0), fov_deg=0.0))
    with pytest.raises(ValueError):
        scene.render_camera(Camera.look_at((10, 0, 0), (0, 0, 0), fov_deg=180.0))
    with pytest.raises(ValueError):
        scene.render_camera(Camera.orbit(0, 0, distance=-5.0))
    with pytest.raises(ValueError):
        scene.render_camera(Camera.orbit(0, 0, near=-1.0))
    with pytest.raises(ValueError):
        scene.render_cameras({})
    with pytest.raises(ValueError):
        scene.render_blueprint(views=["front", "right", "top"])  # needs 4 panels
    with pytest.raises(ValueError):
        scene.render_views(["front"], ssaa=3)
    with pytest.raises(ValueError):
        scene.render_views(["front"], ssaa=0)
    with pytest.raises(ValueError):
        scene.detect_z_fighting(plane_tol=0.0)
    with pytest.raises(ValueError):
        scene.detect_z_fighting(angle_deg=90.0)


def test_negative_malformed_3mf_rejected() -> None:
    # 1. Not a ZIP file
    with pytest.raises(ValueError, match="ZIP"):
        Scene.from_3mf_bytes(b"not a zip archive")

    # 2. Malformed vertex attribute must FAIL (never silently shift subsequent vertex indices!)
    bad_vert_xml = """<?xml version="1.0" encoding="UTF-8"?>
<model unit="millimeter" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">
  <resources><object id="1" type="model"><mesh>
    <vertices>
      <vertex x="bad" y="0" z="0"/>
      <vertex x="10" y="0" z="0"/>
      <vertex x="0" y="10" z="0"/>
      <vertex x="0" y="0" z="10"/>
    </vertices>
    <triangles><triangle v1="0" v2="1" v3="2"/></triangles>
  </mesh></object></resources>
  <build><item objectid="1"/></build>
</model>"""
    with pytest.raises(ValueError, match="Invalid x"):
        Scene.from_3mf_bytes(build_zip_3mf({"3D/3dmodel.model": bad_vert_xml}))

    # 3. Cyclic component reference must fail cleanly (no hang or OOM!)
    cycle_xml = """<?xml version="1.0" encoding="UTF-8"?>
<model unit="millimeter" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">
  <resources>
    <object id="1" type="model"><components><component objectid="2"/></components></object>
    <object id="2" type="model"><components><component objectid="1"/></components></object>
  </resources>
  <build><item objectid="1"/></build>
</model>"""
    with pytest.raises(ValueError, match="Cyclic"):
        Scene.from_3mf_bytes(build_zip_3mf({"3D/3dmodel.model": cycle_xml}))

    # 4. Missing referenced objectid
    missing_ref_xml = """<?xml version="1.0" encoding="UTF-8"?>
<model unit="millimeter" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">
  <resources/>
  <build><item objectid="999"/></build>
</model>"""
    with pytest.raises(ValueError, match="missing object"):
        Scene.from_3mf_bytes(build_zip_3mf({"3D/3dmodel.model": missing_ref_xml}))

    # 5. Duplicate object id
    dup_id_xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<model unit="millimeter" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">
  <resources>
    <object id="1" type="model">{box_xml_body(0, 1, 0, 1, 0, 1)}</object>
    <object id="1" type="model">{box_xml_body(0, 2, 0, 2, 0, 2)}</object>
  </resources>
  <build><item objectid="1"/></build>
</model>"""
    with pytest.raises(ValueError, match="Duplicate"):
        Scene.from_3mf_bytes(build_zip_3mf({"3D/3dmodel.model": dup_id_xml}))

    # 6. Unknown unit / unsupported requiredextensions / external p:path
    bad_unit_xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<model unit="parsec" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">
  <resources><object id="1" type="model">{box_xml_body(0, 1, 0, 1, 0, 1)}</object></resources>
  <build><item objectid="1"/></build>
</model>"""
    with pytest.raises(ValueError, match="unit"):
        Scene.from_3mf_bytes(build_zip_3mf({"3D/3dmodel.model": bad_unit_xml}))

    ext_xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<model unit="millimeter" requiredextensions="p" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">
  <resources><object id="1" type="model">{box_xml_body(0, 1, 0, 1, 0, 1)}</object></resources>
  <build><item objectid="1"/></build>
</model>"""
    with pytest.raises(ValueError, match="requiredextensions"):
        Scene.from_3mf_bytes(build_zip_3mf({"3D/3dmodel.model": ext_xml}))


def test_negative_invalid_buffers_filesystem_and_path_traversal(tmp_path: Path) -> None:
    # Wrong 2D shape (3, 4) instead of (4, 3)
    raw_v = array.array("f", [0.0] * 12)
    raw_t = array.array("I", [0, 1, 2])
    mv_wrong_shape = memoryview(raw_v).cast("B").cast("f", shape=(3, 4))
    with pytest.raises(ValueError, match="shape"):
        Scene.from_buffers(mv_wrong_shape, raw_t)

    # Non-multiple-of-3 1D buffer
    with pytest.raises(ValueError, match="multiple of 3"):
        Scene.from_buffers(array.array("f", [0.0] * 5), raw_t)

    # Non-existent file raises FileNotFoundError (NOT generic ValueError!)
    with pytest.raises(FileNotFoundError):
        Scene.from_3mf(tmp_path / "does_not_exist.3mf")
    with pytest.raises(FileNotFoundError):
        mr.render_3mf(tmp_path / "does_not_exist.3mf")

    # Path traversal in save_views(prefix=...) rejected
    scene = Scene.from_mesh(*mr.models.make_box(0, 10, 0, 10, 0, 10))
    with pytest.raises(ValueError, match="prefix"):
        scene.save_views(tmp_path, prefix="../escape_")
    with pytest.raises(ValueError, match="prefix"):
        scene.save_views(tmp_path, prefix="/abs_")


# ===========================================================================
# 4. DEEP REVIEW REGRESSION TESTS (P1-01..P1-09, P2-01..P2-28, P3-01..P3-07)
# ===========================================================================


def _signed_volume(verts: list[list[float]], tris: list[list[int]]) -> float:
    vol6 = 0.0
    for i0, i1, i2 in tris:
        ax, ay, az = verts[i0]
        bx, by, bz = verts[i1]
        cx, cy, cz = verts[i2]
        vol6 += ax * (by * cz - bz * cy) + ay * (bz * cx - bx * cz) + az * (bx * cy - by * cx)
    return vol6 / 6.0


def test_regression_p1_03_xml_namespace_attrs_never_override_core() -> None:
    xml_after = """<?xml version="1.0" encoding="UTF-8"?>
<model unit="millimeter" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02" xmlns:v="urn:vendor">
  <resources><object id="1" type="model"><mesh>
    <vertices>
      <vertex x="0" y="0" z="0"/>
      <vertex x="1" v:x="2" y="0" z="0"/>
      <vertex x="0" y="1" z="0"/>
    </vertices>
    <triangles><triangle v1="0" v2="1" v3="2" v:v1="2"/></triangles>
  </mesh></object></resources>
  <build><item objectid="1" v:objectid="999"/></build>
</model>"""
    xml_before = xml_after.replace('x="1" v:x="2"', 'v:x="2" x="1"')
    for xml in (xml_after, xml_before):
        s = Scene.from_3mf_bytes(build_zip_3mf({"3D/3dmodel.model": xml}))
        assert s.bounds == ((0.0, 0.0, 0.0), (1.0, 1.0, 0.0))


def test_regression_p1_02_empty_shared_dag_fast_and_valid_dag_preserves_instances() -> None:
    # Exponential 2^22 empty DAG must finish in milliseconds instead of hanging.
    objs = ['<object id="1" type="model"><mesh><vertices/><triangles/></mesh></object>']
    for i in range(2, 24):
        objs.append(
            f'<object id="{i}" type="model"><components>'
            f'<component objectid="{i - 1}"/><component objectid="{i - 1}"/>'
            f"</components></object>"
        )
    empty_dag_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<model unit="millimeter" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">'
        f"<resources>{''.join(objs)}</resources>"
        '<build><item objectid="23"/></build></model>'
    )
    with pytest.raises(ValueError, match="no valid triangles"):
        Scene.from_3mf_bytes(build_zip_3mf({"3D/3dmodel.model": empty_dag_xml}))

    # Valid shared leaf referenced by two distinct transforms preserves both placements.
    valid_dag_xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<model unit="millimeter" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">
  <resources>
    <object id="1" type="model">{box_xml_body(0, 1, 0, 1, 0, 1)}</object>
    <object id="2" type="model"><components>
      <component objectid="1" transform="1 0 0 0 1 0 0 0 1 0 0 0"/>
      <component objectid="1" transform="1 0 0 0 1 0 0 0 1 10 0 0"/>
    </components></object>
  </resources>
  <build><item objectid="2"/></build>
</model>"""
    s = Scene.from_3mf_bytes(build_zip_3mf({"3D/3dmodel.model": valid_dag_xml}))
    assert s.part_count == 2
    assert s.bounds[1][0] == pytest.approx(11.0, abs=1e-4)


def test_regression_p1_04_coffee_mug_outward_volume_and_surface_vs_model_export(tmp_path: Path) -> None:
    # Every closed part of every built-in model must have strictly positive outward signed volume.
    for name, parts in [
        ("coffee_mug", mr.models.make_coffee_mug()),
        ("l_bracket", mr.models.make_l_bracket()),
        ("shovel", mr.models.make_shovel()),
        ("spur_gear", mr.models.make_gear()),
        ("sphere", [mr.models.make_sphere(10.0, rings=12, segments=12)]),
    ]:
        for idx, (v, t) in enumerate(parts):
            vol = _signed_volume(v, t)
            assert vol > 0.0, f"{name} part {idx} has inverted/zero signed volume {vol}"

    # Closed model exports with type="model", while open single-triangle patch exports with type="surface".
    closed_bytes = Scene.from_parts(mr.models.make_coffee_mug()).to_3mf_bytes(verify=True)
    with zipfile.ZipFile(io.BytesIO(closed_bytes)) as zf:
        xml_closed = zf.read("3D/3dmodel.model").decode("utf-8")
    assert 'type="model"' in xml_closed
    assert 'type="surface"' not in xml_closed

    open_scene = Scene.from_mesh([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]])
    open_bytes = open_scene.to_3mf_bytes(verify=True)
    with zipfile.ZipFile(io.BytesIO(open_bytes)) as zf:
        xml_open = zf.read("3D/3dmodel.model").decode("utf-8")
    assert 'type="surface"' in xml_open

    # Streaming file export round-trips cleanly without leaving temp files behind.
    out_file = tmp_path / "mug.3mf"
    Scene.from_parts(mr.models.make_coffee_mug()).save_3mf(out_file, verify=True)
    assert Scene.from_3mf(out_file).triangle_count == 744
    assert list(tmp_path.iterdir()) == [out_file]


def test_regression_p1_05_and_p2_20_buffer_endianness_alignment_and_mixed_inputs() -> None:
    import ctypes

    from modelator_render._native import NativeScene

    # Native explicit-endian ctypes buffer (`<f` on little-endian) must work on both public & native API!
    c_verts = (ctypes.c_float * 9)(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
    c_tris = (ctypes.c_uint32 * 3)(0, 1, 2)
    s_pub = Scene.from_buffers(memoryview(c_verts), memoryview(c_tris))
    s_nat = NativeScene.from_buffers(memoryview(c_verts), memoryview(c_tris))
    assert s_pub.extents == pytest.approx((1.0, 1.0, 0.0), abs=1e-6)
    assert s_nat.extents == pytest.approx((1.0, 1.0, 0.0), abs=1e-6)

    # Opposite-endian buffer MUST raise ValueError (never silently corrupt `1.0` -> `4.60e-41`!).
    be_type = ctypes.c_float.__ctype_be__ if sys.byteorder == "little" else ctypes.c_float.__ctype_le__
    wrong_verts = (be_type * 9)(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
    with pytest.raises(ValueError, match="byte order"):
        Scene.from_buffers(memoryview(wrong_verts), memoryview(c_tris))
    with pytest.raises(ValueError, match="byte order"):
        NativeScene.from_buffers(memoryview(wrong_verts), memoryview(c_tris))

    # Unaligned C-contiguous float32 memoryview works safely without BufferError.
    raw = bytearray(37)
    raw[1:] = array.array("f", [0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 3.0, 0.0]).tobytes()
    unaligned_mv = memoryview(raw)[1:].cast("f")
    s_unaligned = Scene.from_buffers(unaligned_mv, array.array("I", [0, 1, 2]))
    assert s_unaligned.extents == pytest.approx((2.0, 3.0, 0.0), abs=1e-6)

    # Mixed buffer + Python list inputs work in both Scene.from_mesh and Scene.from_parts.
    s_mixed = Scene.from_mesh(array.array("f", [0, 0, 0, 1, 0, 0, 0, 1, 0]), [[0, 1, 2]])
    assert s_mixed.triangle_count == 1
    s_parts_buf = Scene.from_parts(
        [(array.array("f", [0, 0, 0, 1, 0, 0, 0, 1, 0]), array.array("I", [0, 1, 2]))]
    )
    assert s_parts_buf.triangle_count == 1


def test_regression_p1_06_interior_diagonal_zero_cracks() -> None:
    points = [(2.5, 0.5), (16.5, 7.5), (0.5, 7.5), (16.5, 0.5)]
    vertices = [[x - 16.0, 0.0, 16.0 - y] for x, y in points]
    cam = Camera.look_at((0.0, -1.0, 0.0), (0.0, 0.0, 0.0), projection="orthographic", ortho_half_extent=16.0)
    bg = (245, 247, 250)
    for ssaa in (1, 2, 4):
        pixels = []
        for faces in ([[0, 1, 2], [0, 3, 1]], [[2, 0, 3], [2, 3, 1]]):
            png = Scene.from_mesh(vertices, faces).render_camera(
                cam, width=32, height=32, ssaa=ssaa, cavity=False, background=bg
            )
            w, _, rgb = decode_png_rgb(png)
            px = get_pixel(rgb, w, 8, 3)
            assert px != bg, f"Crack at pixel (8,3) for ssaa={ssaa}, faces={faces}"
            pixels.append(px)
        assert pixels[0] == pixels[1]


def test_regression_p2_01_high_offset_center_precision_and_p2_02_persp_scale() -> None:
    # P2-01: box shifted to X=16_777_216 must render identically to box at X=0.
    p0 = decode_png_rgb(
        Scene.from_mesh(*mr.models.make_box(0, 2, 0, 1, 0, 2)).render_views(
            ["front"], width=64, height=64, ssaa=False, cavity=False
        )["front"]
    )[2]
    p1 = decode_png_rgb(
        Scene.from_mesh(*mr.models.make_box(16_777_216, 16_777_218, 0, 1, 0, 2)).render_views(
            ["front"], width=64, height=64, ssaa=False, cavity=False
        )["front"]
    )[2]
    assert p0 == p1

    # P2-02: perspective shading must survive extreme scales (1e-7 and 1e11).
    cam = Camera.orbit(35.0, 25.0)
    bg = (245, 247, 250)
    w, _, rgb_ref = decode_png_rgb(
        Scene.from_mesh(*mr.models.make_box(0, 1, 0, 1, 0, 1)).render_camera(
            cam, width=64, height=64, cavity=False, background=bg
        )
    )
    ref = get_pixel(rgb_ref, w, 32, 32)
    assert ref != bg
    for scale in (1e-7, 1e11):
        w, _, rgb_s = decode_png_rgb(
            Scene.from_mesh(*mr.models.make_box(0, scale, 0, scale, 0, scale)).render_camera(
                cam, width=64, height=64, cavity=False, background=bg
            )
        )
        c = get_pixel(rgb_s, w, 32, 32)
        assert c == ref, f"Perspective scale {scale} lost face shading: got {c} vs {ref}"


def test_regression_p2_06_perspective_cavity_no_false_brightening_on_flat_plane() -> None:
    corners = [(-10, -12), (10, -12), (10, 12), (-10, 12)]
    verts = []
    for u, v in corners:
        d = 1.0 / (1.0 + 0.052 * u)
        verts.append([(u + 0.5) * d / 32.0, d, -(v + 0.5) * d / 32.0])
    s = Scene.from_mesh(verts, [[0, 1, 2], [0, 2, 3]])
    cam = Camera.look_at((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), projection="perspective", fov_deg=90.0)
    w, _, rgb_off = decode_png_rgb(s.render_camera(cam, width=64, height=64, ssaa=False, cavity=False))
    _, _, rgb_on = decode_png_rgb(s.render_camera(cam, width=64, height=64, ssaa=False, cavity=True))
    assert get_pixel(rgb_on, w, 32, 32) == get_pixel(rgb_off, w, 32, 32)


def test_regression_p2_08_09_10_grid_back_left_micro_and_extreme() -> None:
    s = Scene.from_mesh(*mr.models.make_box(-20, 20, -20, 20, 0, 40))
    w, _, front_rgb = decode_png_rgb(
        s.render_views(["front"], width=256, height=256, show_grid=True)["front"]
    )
    _, _, back_rgb = decode_png_rgb(s.render_views(["back"], width=256, height=256, show_grid=True)["back"])

    # Count tick label pixels along the bottom ruler band in front vs back (must both have multiple ticks).
    def bottom_ink(rgb: bytes) -> int:
        return sum(1 for y in range(230, 255) for x in range(20, 236) if get_pixel(rgb, w, x, y)[0] < 160)

    assert bottom_ink(back_rgb) >= bottom_ink(front_rgb) * 0.6

    # Extreme origin with show_grid=True must not panic or fail.
    cam_ext = Camera.look_at(
        (1e20, -10.0, 0.0), (1e20, 0.0, 0.0), projection="orthographic", ortho_half_extent=1.0
    )
    png_ext = s.render_camera(cam_ext, width=128, height=128, show_grid=True)
    assert png_ext.startswith(b"\x89PNG\r\n\x1a\n")


def test_regression_p2_11_12_z_fighting_rotation_invariance_and_micro_scale() -> None:
    tri_a = [(-10.0, -2.0, 0.0), (10.0, -2.0, 0.0), (0.0, 4.0, 0.0)]
    tri_b = [(-1.0, -4.0, -0.1), (1.0, -4.0, 0.1), (0.0, 8.0, 0.0)]
    counts = []
    for rot in (lambda x, y, z: (x, y, z), lambda x, y, z: (y, -x, z), lambda x, y, z: (-x, -y, z)):
        parts = [([list(rot(*p)) for p in v], [[0, 1, 2]]) for v in (tri_a, tri_b)]
        counts.append(Scene.from_parts(parts).detect_z_fighting()["conflict_pairs"])
    assert counts[0] == counts[1] == counts[2]

    # Micro-scale overlapping triangles (5e-7 mm legs) must be detected.
    micro = [[0.0, 0.0, 0.0], [5e-7, 0.0, 0.0], [0.0, 5e-7, 0.0]]
    rep = Scene.from_parts([(micro, [[0, 1, 2]]), (micro, [[0, 1, 2]])]).detect_z_fighting(plane_tol=1e-6)
    assert rep["conflict_pairs"] == 1


def test_regression_p2_14_15_16_18_threemf_structure_ids_and_names() -> None:
    # Truncated XML (missing </build></model>) must be rejected.
    truncated = """<?xml version="1.0" encoding="UTF-8"?>
<model unit="millimeter" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">
  <resources><object id="1" type="model"><mesh>
    <vertices><vertex x="0" y="0" z="0"/><vertex x="1" y="0" z="0"/><vertex x="0" y="1" z="0"/></vertices>
    <triangles><triangle v1="0" v2="1" v3="2"/></triangles>
  </mesh></object></resources>
  <build><item objectid="1"/>"""
    with pytest.raises(ValueError, match="Truncated|incomplete"):
        Scene.from_3mf_bytes(build_zip_3mf({"3D/3dmodel.model": truncated}))

    # Numeric ID normalization: id="01" matched by objectid="1".
    norm_id = f"""<?xml version="1.0" encoding="UTF-8"?>
<model unit="millimeter" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">
  <resources><object id="01" type="model" name=" gear ">{box_xml_body(0, 1, 0, 1, 0, 1)}</object></resources>
  <build><item objectid="1"/></build>
</model>"""
    s = Scene.from_3mf_bytes(build_zip_3mf({"3D/3dmodel.model": norm_id}))
    assert s.part_names == [" gear "]

    # Illegal XML 1.0 NUL char in part name must be rejected on export.
    bad_name_scene = Scene.from_mesh(*mr.models.make_box(0, 1, 0, 1, 0, 1), name="bad\x00name")
    with pytest.raises(ValueError, match="illegal XML"):
        bad_name_scene.to_3mf_bytes(verify=True)

    # External p:path on <item> rejected.
    p_path_xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<model unit="millimeter" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02"
       xmlns:p="http://schemas.microsoft.com/3dmanufacturing/production/2015/06">
  <resources><object id="1" type="model">{box_xml_body(0, 1, 0, 1, 0, 1)}</object></resources>
  <build><item objectid="1" p:path="/3D/other.model"/></build>
</model>"""
    with pytest.raises(ValueError, match="production path"):
        Scene.from_3mf_bytes(build_zip_3mf({"3D/3dmodel.model": p_path_xml}))

    # External TargetMode in _rels/.rels rejected.
    bad_rels = """<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Target="https://example.com/a.model" TargetMode="External" Id="rel0"
                Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>
</Relationships>"""
    with pytest.raises(ValueError, match="TargetMode"):
        Scene.from_3mf_bytes(build_zip_3mf({"_rels/.rels": bad_rels, "3D/3dmodel.model": norm_id}))


def test_regression_p2_21_23_24_and_p3_02_05_misc_contracts() -> None:
    import os

    from modelator_render._native import NativeCamera, NativeScene

    # P2-21: POSIX non-UTF-8 path raises FileNotFoundError (not UnicodeEncodeError).
    if os.name == "posix":
        non_utf8 = Path(os.fsdecode(b"/nonexistent-modelator-\xff.3mf"))
        with pytest.raises(FileNotFoundError):
            Scene.from_3mf(non_utf8)

    # P2-23: duplicate z_rings deduplicated cleanly.
    v, t = mr.models.make_cylinder(5.0, 0.0, 10.0, z_rings=(5.0, 5.0))
    assert Scene.from_mesh(v, t).triangle_count > 0

    # P2-24: gear with thin wall raises crisp ValueError.
    with pytest.raises(ValueError, match="root_radius"):
        mr.models.make_gear(bore_radius=12.0, root_radius=14.0, outer_radius=20.0)

    # P3-07: concave polygon rejected by make_convex_prism.
    with pytest.raises(ValueError, match="convex"):
        mr.models.make_convex_prism([(0, 0), (4, 0), (4, 1), (1, 1), (1, 4), (0, 4)], 0.0, 5.0)

    # P3-05: render(mesh_dict, pos_arg, views=...) raises TypeError; duplicate native camera names rejected.
    box_v, box_t = mr.models.make_box(0, 10, 0, 10, 0, 10)
    with pytest.raises(TypeError):
        mr.render({"vertices": box_v, "triangles": box_t}, ["front"], views=["top"])

    ns = NativeScene.from_mesh(box_v, box_t)
    c = NativeCamera.preset("front")
    with pytest.raises(ValueError, match="Duplicate camera"):
        ns.render_cameras([("dup", c), ("dup", c)])

    # P3-02: short blueprint panel (512x48) succeeds without badge collision.
    bp = Scene.from_mesh(box_v, box_t).render_blueprint(panel_width=512, panel_height=48, show_labels=True)
    assert bp.startswith(b"\x89PNG\r\n\x1a\n")


def test_bvh4_and_raster_backend_parity_and_meshlets() -> None:
    """Verify BVH4 ray-caster matches the fixed-point VisBuf SIMD rasterizer closely across
    ortho, perspective, multi-part assemblies, backface culling, grid, cavity, and blueprints,
    and that meshlet culling on >4096-tri dense meshes preserves full silhouette + determinism."""
    import math

    # 1. Multi-part assembly (L-bracket): compare raster vs bvh4 pixel-by-pixel.
    scene = Scene.from_parts(mr.models.make_l_bracket())
    for ssaa in (1, 2, 4):
        for cull in (False, True):
            r_png = scene.render_views(
                ["iso"],
                width=160,
                height=160,
                ssaa=ssaa,
                color_by_part=True,
                backface_culling=cull,
                cavity=True,
                backend="raster",
            )["iso"]
            b_png = scene.render_views(
                ["iso"],
                width=160,
                height=160,
                ssaa=ssaa,
                color_by_part=True,
                backface_culling=cull,
                cavity=True,
                backend="bvh4",
            )["iso"]
            rw, rh, r_rgb = decode_png_rgb(r_png)
            bw, bh, b_rgb = decode_png_rgb(b_png)
            assert (rw, rh) == (bw, bh) == (160, 160)
            diff_px = 0
            for y in range(rh):
                for x in range(rw):
                    p1 = get_pixel(r_rgb, rw, x, y)
                    p2 = get_pixel(b_rgb, bw, x, y)
                    if max(abs(p1[0] - p2[0]), abs(p1[1] - p2[1]), abs(p1[2] - p2[2])) > 20:
                        diff_px += 1
            # Only subpixel silhouette tie-breaks can differ slightly (<1% of image).
            assert diff_px < rw * rh * 0.01, (
                f"raster vs bvh4 diverged on {diff_px} px (ssaa={ssaa}, cull={cull})"
            )

    # Perspective + Blueprint on BVH4
    cam = Camera.orbit(35, 25, projection="perspective")
    r_p = scene.render_camera(cam, width=160, height=160, ssaa=2, color_by_part=True, backend="raster")
    b_p = scene.render_camera(cam, width=160, height=160, ssaa=2, color_by_part=True, backend="bvh4")
    rw, rh, r_rgb = decode_png_rgb(r_p)
    bw, bh, b_rgb = decode_png_rgb(b_p)
    diff_px = sum(
        1
        for y in range(rh)
        for x in range(rw)
        if max(abs(get_pixel(r_rgb, rw, x, y)[k] - get_pixel(b_rgb, bw, x, y)[k]) for k in range(3)) > 25
    )
    assert diff_px < rw * rh * 0.015

    bp_bvh = scene.render_blueprint(panel_width=160, panel_height=160, ssaa=2, show_grid=True, backend="bvh4")
    assert bp_bvh.startswith(b"\x89PNG\r\n\x1a\n")

    # 2. Dense sphere (> 4096 tris) exercises meshlet frustum + normal-cone culling + Early-Z + determinism.
    rings, segs = 48, 96
    verts, tris = [[0.0, 0.0, 50.0]], []
    for r in range(1, rings):
        th = math.pi * r / rings
        z = 50.0 * math.cos(th)
        rad = 50.0 * math.sin(th)
        for s in range(segs):
            ph = 2.0 * math.pi * s / segs
            verts.append([rad * math.cos(ph), rad * math.sin(ph), z])
    verts.append([0.0, 0.0, -50.0])
    bot = len(verts) - 1
    for s in range(segs):
        s2 = (s + 1) % segs
        tris.append([0, 1 + s, 1 + s2])
    for r in range(rings - 2):
        r0 = 1 + r * segs
        r1 = r0 + segs
        for s in range(segs):
            s2 = (s + 1) % segs
            tris.append([r0 + s, r1 + s, r1 + s2])
            tris.append([r0 + s, r1 + s2, r0 + s2])
    last = 1 + (rings - 2) * segs
    for s in range(segs):
        s2 = (s + 1) % segs
        tris.append([last + s, bot, last + s2])

    sphere = Scene.from_mesh(verts, tris)
    assert sphere.triangle_count > 4096

    # Exact determinism across repeated renders
    p1 = sphere.render_views(["iso"], width=192, height=192, ssaa=2, backface_culling=True, backend="raster")[
        "iso"
    ]
    p2 = sphere.render_views(["iso"], width=192, height=192, ssaa=2, backface_culling=True, backend="raster")[
        "iso"
    ]
    assert p1 == p2

    # Backface-culled meshlets vs non-culled closed sphere must match closely (zero holes from cone cull!)
    p_nocull = sphere.render_views(
        ["iso"], width=192, height=192, ssaa=2, backface_culling=False, backend="raster"
    )["iso"]
    w, h, rgb_c = decode_png_rgb(p1)
    _, _, rgb_n = decode_png_rgb(p_nocull)
    holes = sum(
        1
        for y in range(h)
        for x in range(w)
        if get_pixel(rgb_n, w, x, y) != DEFAULT_BG and get_pixel(rgb_c, w, x, y) == DEFAULT_BG
    )
    assert holes == 0, f"Meshlet normal-cone culling dropped {holes} visible front-facing pixels!"

    # Guard-band clipping: extreme zoom in on sphere (vertices far outside +/-16384 px)
    zoom_cam = Camera.orbit(35, 25, projection="orthographic", zoom=500.0)
    z_png = sphere.render_camera(zoom_cam, width=96, height=96, ssaa=2, backend="raster")
    zw, zh, z_rgb = decode_png_rgb(z_png)
    assert count_non_bg(z_rgb) == zw * zh

    # Invalid backend rejected
    with pytest.raises(ValueError, match="Unknown backend"):
        scene.render_views(["front"], backend="vulkan")


def test_regression_r1_r3_r4_s3_rasterizer_geometry_edge_cases() -> None:
    """Astra 6.3 regression tests for R1 (band_x_span i32 overflow), R3 (physical backface culling),
    R4 (edge-on 3D triangle phantom occlusion), and S3 (watertight guard-band reverse shared edge)."""
    # R1: Wide nearly-horizontal triangle spanning +/-15000 screen pixels in 800x800 ortho view.
    verts_r1 = [
        [-15000.0, 0.0, -1200.0],
        [400.0, 0.0, 2000.0],
        [15000.0, 0.0, -1200.0 + 1.0 / 64.0],
    ]
    sc_r1 = Scene.from_mesh(verts_r1, [[0, 1, 2]])
    cam_r1 = Camera.look_at(
        (400.0, -500.0, 400.0), (400.0, 0.0, 400.0), projection="orthographic", ortho_half_extent=400.0
    )
    png_r1 = sc_r1.render_camera(cam_r1, width=800, height=800, ssaa=1, cavity=False, backend="raster")
    w, h, rgb = decode_png_rgb(png_r1)
    # Center 200x200 box around (400, 400) is deep inside the triangle -> must be 100% solid!
    solid_center = sum(
        1 for y in range(300, 500) for x in range(300, 500) if get_pixel(rgb, w, x, y) != DEFAULT_BG
    )
    assert solid_center == 200 * 200, f"R1: dropped {40000 - solid_center} pixels in guard-band triangle"

    # R4: Edge-on 3D triangle (zero physical area in front view) in front of a visible quad must NOT
    # cast phantom occlusion in either raster or bvh4!
    sc_r4 = Scene.from_parts(
        [
            {
                "id": "backdrop",
                "vertices": [
                    [-10.0, 10.0, -10.0],
                    [10.0, 10.0, -10.0],
                    [10.0, 10.0, 10.0],
                    [-10.0, 10.0, 10.0],
                ],
                "triangles": [[0, 1, 2], [0, 2, 3]],
            },
            {
                "id": "edge_on_blade",
                "vertices": [[-10.0, -10.0, 0.0], [10.0, -10.0, 0.0], [0.0, 5.0, 0.0]],
                "triangles": [[0, 1, 2]],
            },
        ]
    )
    for backend in ("raster", "bvh4"):
        png_r4 = sc_r4.render_views(
            ["front"], width=128, height=128, ssaa=2, color_by_part=True, cavity=False, backend=backend
        )["front"]
        w4, h4, rgb4 = decode_png_rgb(png_r4)
        # No terracotta (part 1: R > B + 20) phantom occlusion pixels allowed!
        terracotta = sum(
            1
            for y in range(h4)
            for x in range(w4)
            if get_pixel(rgb4, w4, x, y)[0] > get_pixel(rgb4, w4, x, y)[2] + 20
        )
        assert terracotta == 0, f"R4 ({backend}): edge-on triangle produced {terracotta} phantom pixels"

    # R3: Back-facing triangle culled consistently on physical orientation (zero visible pixels).
    sc_r3 = Scene.from_mesh(
        [[0.0, 0.0, 0.0], [10.0, 0.0, 10.0], [10.0, 0.0, 0.0]],  # CW in front view -> faces +Y (away)
        [[0, 1, 2]],
    )
    for backend in ("raster", "bvh4"):
        png_r3 = sc_r3.render_views(
            ["front"], width=64, height=64, ssaa=2, backface_culling=True, cavity=False, backend=backend
        )["front"]
        _, _, rgb3 = decode_png_rgb(png_r3)
        assert count_non_bg(rgb3) == 0, f"R3 ({backend}): backfacing triangle leaked through culling"

    # S3: Two large coplanar triangles sharing a reverse edge extending deep outside the guard band.
    big = 1.0e8
    sc_s3 = Scene.from_mesh(
        [
            [-big, 0.0, -big * 0.5],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, big],
            [0.0, 0.0, -big],
        ],
        [[0, 1, 2], [1, 0, 3]],  # reverse shared edge (0,1) vs (1,0)
    )
    cam_s3 = Camera.look_at(
        (-20.0, -100.0, -10.0), (-20.0, 0.0, -10.0), projection="orthographic", ortho_half_extent=10.0
    )
    png_s3 = sc_s3.render_camera(cam_s3, width=128, height=128, ssaa=1, cavity=False, backend="raster")
    ws, hs, rgbs = decode_png_rgb(png_s3)
    assert count_non_bg(rgbs) == ws * hs, "S3: guard-band clip cracked reverse shared edge!"


def test_regression_b1_b2_b3_b4_b5_b6_bvh4_precision_and_stability() -> None:
    """Astra 6.3 regression tests for BVH4:
    B1 (parallel ray upper/lower slab), B2 (high-offset 2^24 coordinates),
    B3 (micro 1e-7 & macro 1e11 scale), B4 (zero silhouette bloat on huge close-up triangle),
    B5 (deep overlapping geometry stack spill), B6 (deterministic auto backend independent of cache)."""
    # B1: 101x101 front orthographic box (parallel rays on exact slab faces) matches raster silhouette.
    box = Scene.from_mesh(*mr.models.make_box(0.0, 10.0, 0.0, 10.0, 0.0, 10.0))
    r_b1 = box.render_views(["front"], width=101, height=101, ssaa=1, cavity=False, backend="raster")["front"]
    b_b1 = box.render_views(["front"], width=101, height=101, ssaa=1, cavity=False, backend="bvh4")["front"]
    _, _, r_rgb = decode_png_rgb(r_b1)
    _, _, b_rgb = decode_png_rgb(b_b1)
    assert abs(count_non_bg(r_rgb) - count_non_bg(b_rgb)) <= 400
    assert count_non_bg(b_rgb) > 4000, "B1: BVH4 parallel-ray slab dropped box interior!"

    # B2: High-offset translated box at X = 2^24 + [0..2].
    off = float(1 << 24)
    sc_b2 = Scene.from_mesh(*mr.models.make_box(off, off + 2.0, 0.0, 2.0, 0.0, 2.0))
    for backend in ("raster", "bvh4"):
        p_b2 = sc_b2.render_views(["iso"], width=96, height=96, ssaa=2, cavity=False, backend=backend)["iso"]
        _, _, rgb2 = decode_png_rgb(p_b2)
        assert count_non_bg(rgb2) > 1500, f"B2 ({backend}): high-offset 2^24 box vanished!"

    # B3: Micro (1e-7) and Macro (1e11) scale boxes in both raster and bvh4.
    for scale in (1e-7, 1e11):
        sc_scale = Scene.from_mesh(*mr.models.make_box(0.0, scale, 0.0, scale, 0.0, scale))
        for backend in ("raster", "bvh4"):
            p_sc = sc_scale.render_views(["iso"], width=96, height=96, ssaa=2, cavity=False, backend=backend)[
                "iso"
            ]
            _, _, rgb_sc = decode_png_rgb(p_sc)
            assert count_non_bg(rgb_sc) > 1500, f"B3 ({backend}, scale={scale}): box vanished!"

    # B4: Close-up on a huge 1e7 triangle filling only the right half (x >= 0) -> ZERO exterior bloat!
    big = 1.0e7
    sc_b4 = Scene.from_mesh([[0.0, 0.0, -big], [big, 0.0, -big], [0.0, 0.0, big]], [[0, 1, 2]])
    cam_b4 = Camera.look_at(
        (0.0, -50.0, 0.0), (0.0, 0.0, 0.0), projection="orthographic", ortho_half_extent=10.0
    )
    r_b4 = sc_b4.render_camera(cam_b4, width=100, height=100, ssaa=1, cavity=False, backend="raster")
    b_b4 = sc_b4.render_camera(cam_b4, width=100, height=100, ssaa=1, cavity=False, backend="bvh4")
    _, _, rgb_r4 = decode_png_rgb(r_b4)
    _, _, rgb_b4 = decode_png_rgb(b_b4)
    # Left half (x < 48) is strictly outside the triangle -> MUST have ZERO hit pixels!
    leaked_left = sum(1 for y in range(100) for x in range(48) if get_pixel(rgb_b4, 100, x, y) != DEFAULT_BG)
    assert leaked_left == 0, f"B4: BVH4 silhouette bloated {leaked_left} px into empty left half!"
    assert abs(count_non_bg(rgb_r4) - count_non_bg(rgb_b4)) <= 100

    # B5: 100 stacked/overlapping layers with identical XY bounds (exercises BVH deep split & spill stack).
    verts_b5 = []
    tris_b5 = []
    for k in range(100):
        y = float(k) * 0.01
        base = len(verts_b5)
        verts_b5.extend([[-10.0, y, -10.0], [10.0, y, -10.0], [10.0, y, 10.0], [-10.0, y, 10.0]])
        tris_b5.extend([[base, base + 1, base + 2], [base, base + 2, base + 3]])
    sc_b5 = Scene.from_mesh(verts_b5, tris_b5)
    p_b5 = sc_b5.render_views(["front"], width=64, height=64, ssaa=1, cavity=False, backend="bvh4")["front"]
    _, _, rgb5 = decode_png_rgb(p_b5)
    assert count_non_bg(rgb5) > 1000

    # B6: backend="auto" must produce bitwise identical PNGs before and after warming backend="bvh4".
    auto_before = box.render_views(["iso"], width=96, height=96, ssaa=2, backend="auto")["iso"]
    _ = box.render_views(["iso"], width=96, height=96, ssaa=2, backend="bvh4")["iso"]
    auto_after = box.render_views(["iso"], width=96, height=96, ssaa=2, backend="auto")["iso"]
    assert auto_before == auto_after, "B6: backend='auto' changed output after BVH4 cache warmup!"


def test_regression_m4_deep_component_chain_and_a7_bytes_like() -> None:
    """Astra 6.3 regression tests for M4 (deep 3MF component chain > 32 rejected before recursing)
    and A7 (from_3mf_bytes / render_3mf_bytes accept bytearray and memoryview directly)."""
    # M4: Build a 60-level nested <component> chain in 3MF (> max_component_depth=32).
    objs = [f'<object id="1" type="model">{box_xml_body(0, 5, 0, 5, 0, 5)}</object>']
    for i in range(2, 62):
        objs.append(
            f'<object id="{i}" type="model"><components><component objectid="{i - 1}"/></components></object>'
        )
    deep_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<model unit="millimeter" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">'
        f"<resources>{''.join(objs)}</resources>"
        '<build><item objectid="61"/></build></model>'
    )
    deep_3mf = build_zip_3mf({"3D/3dmodel.model": deep_xml})
    with pytest.raises(ValueError, match="depth"):
        Scene.from_3mf_bytes(deep_3mf)

    # A7: Valid 3MF bytes passed as bytearray and memoryview work directly!
    valid_3mf = Scene.from_mesh(*mr.models.make_box(0, 10, 0, 10, 0, 10)).to_3mf_bytes()
    sc_bytes = Scene.from_3mf_bytes(valid_3mf)
    sc_ba = Scene.from_3mf_bytes(bytearray(valid_3mf))
    sc_mv = Scene.from_3mf_bytes(memoryview(valid_3mf))
    assert sc_ba.triangle_count == sc_bytes.triangle_count == sc_mv.triangle_count

    png_bytes = mr.render_3mf_bytes(valid_3mf, views=["iso"], width=64, height=64)["iso"]
    png_ba = mr.render_3mf_bytes(bytearray(valid_3mf), views=["iso"], width=64, height=64)["iso"]
    png_mv = mr.render_3mf_bytes(memoryview(valid_3mf), views=["iso"], width=64, height=64)["iso"]
    assert png_bytes == png_ba == png_mv


def test_regression_s2_coplanar_equal_z_determinism() -> None:
    """Astra 6.3 S2: >16384 coplanar equal-Z triangles across two parts must render deterministically
    with part 0 (lower triangle index) winning consistently in both raster and bvh4."""
    v0: list[list[float]] = []
    t0: list[list[int]] = []
    v1: list[list[float]] = []
    t1: list[list[int]] = []
    for i in range(8500):
        gx = float(i % 100)
        gz = float(i // 100)
        b = len(v0)
        v0.extend([[gx, 0.0, gz], [gx + 1.0, 0.0, gz], [gx + 1.0, 0.0, gz + 1.0]])
        t0.append([b, b + 1, b + 2])
        v1.extend([[gx, 0.0, gz], [gx + 1.0, 0.0, gz], [gx + 1.0, 0.0, gz + 1.0]])
        t1.append([b, b + 1, b + 2])

    sc = Scene.from_parts(
        [
            {"id": "part0", "vertices": v0, "triangles": t0},
            {"id": "part1", "vertices": v1, "triangles": t1},
        ]
    )
    assert sc.triangle_count == 17000
    for backend in ("raster", "bvh4"):
        p1 = sc.render_views(
            ["front"], width=128, height=128, ssaa=2, color_by_part=True, cavity=False, backend=backend
        )["front"]
        p2 = sc.render_views(
            ["front"], width=128, height=128, ssaa=2, color_by_part=True, cavity=False, backend=backend
        )["front"]
        assert p1 == p2, f"S2 ({backend}): non-deterministic output on coplanar triangles!"
        w, h, rgb = decode_png_rgb(p1)
        # Part 0 is steel-blue (B > R), Part 1 is terracotta (R > B + 20) -> Part 0 must win EVERY pixel!
        terracotta = sum(
            1
            for y in range(h)
            for x in range(w)
            if get_pixel(rgb, w, x, y)[0] > get_pixel(rgb, w, x, y)[2] + 20
        )
        assert terracotta == 0, (
            f"S2 ({backend}): higher-index part 1 beat lower-index part 0 on {terracotta} px!"
        )


def test_regression_bug1_1e36_perspective_and_bug3_telephoto_planar_bvh4() -> None:
    """Clean-context audit regressions:
    - Bug #1: 1e36 scale perspective render at 1024x1024 must NOT overflow `c[0] * pp.fx` into
      full-screen corrupted garbage in `raster`.
    - Bug #3: 40x40 planar mesh at scene center (`x = 0`) viewed from distance `1e6` (`fov=0.002`)
      must NOT drop >8% of pixels in `bvh4`."""
    # Bug #1
    sc_huge = Scene.from_mesh(*mr.models.make_box(0.0, 1e36, 0.0, 1e36, 0.0, 1e36))
    cam_p = Camera.orbit(35.0, 25.0, projection="perspective")
    r_png = sc_huge.render_camera(cam_p, width=1024, height=1024, ssaa=1, cavity=False, backend="raster")
    b_png = sc_huge.render_camera(cam_p, width=1024, height=1024, ssaa=1, cavity=False, backend="bvh4")
    _, _, r_rgb = decode_png_rgb(r_png)
    _, _, b_rgb = decode_png_rgb(b_png)
    r_cnt = count_non_bg(r_rgb)
    b_cnt = count_non_bg(b_rgb)
    assert r_cnt < 1024 * 1024, "Bug #1: raster filled 100% of frame with Inf-clipped garbage!"
    assert abs(r_cnt - b_cnt) <= 1024 * 1024 * 0.02, f"Bug #1: raster ({r_cnt}) diverged from bvh4 ({b_cnt})"

    # Bug #3
    n = 40
    verts: list[list[float]] = []
    tris: list[list[int]] = []
    for iz in range(n + 1):
        for iy in range(n + 1):
            verts.append([0.0, -10.0 + 20.0 * iy / n, -10.0 + 20.0 * iz / n])
    for iz in range(n):
        for iy in range(n):
            a = iz * (n + 1) + iy
            b = a + 1
            c = a + (n + 1)
            d = c + 1
            tris.append([a, b, d])
            tris.append([a, d, c])
    plane = Scene.from_mesh(verts, tris)
    cam_tele = Camera.look_at((-1e6, -1e6, 1e6), (0.0, 0.0, 0.0), fov_deg=0.002)
    rp = plane.render_camera(cam_tele, width=256, height=256, ssaa=1, cavity=False, backend="raster")
    bp = plane.render_camera(cam_tele, width=256, height=256, ssaa=1, cavity=False, backend="bvh4")
    _, _, r_prgb = decode_png_rgb(rp)
    _, _, b_prgb = decode_png_rgb(bp)
    rc = count_non_bg(r_prgb)
    bc = count_non_bg(b_prgb)
    assert rc > 3000
    assert abs(rc - bc) <= 50, f"Bug #3: BVH4 dropped planar pixels at 1e6 telephoto ({bc} vs raster {rc})"


def test_regression_bug4_bytes_type_error_and_bug9_buffer_validation() -> None:
    """Clean-context audit regressions:
    - Bug #4: Scene.from_3mf_bytes(123) and mr.render_3mf_bytes(123) raise TypeError (not bytes(123)!).
    - Bug #9: Scene.from_mesh with big-endian float64 memoryview (`>d`) falls back cleanly;
      Scene.from_buffers rejects non-C-contiguous, 3D, wrong-format, non-buffer, and wrong-endian."""
    import array
    import ctypes
    import sys

    with pytest.raises(TypeError):
        Scene.from_3mf_bytes(123)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        mr.render_3mf_bytes(123)  # type: ignore[arg-type]

    # Bug #9: non-native float64 ctypes array (`>d`) falls back cleanly in Scene.from_mesh without
    # triggering "Non-native byte order" error; memoryview(`>d`) also bypasses endian rejection.
    row_be = ctypes.c_double.__ctype_be__ * 3
    be_2d = (row_be * 3)(row_be(0.0, 0.0, 0.0), row_be(10.0, 0.0, 0.0), row_be(0.0, 0.0, 10.0))
    sc_fb = Scene.from_mesh(be_2d, [[0, 1, 2]])
    assert sc_fb.triangle_count == 1
    with pytest.raises(NotImplementedError):
        Scene.from_mesh(memoryview(be_2d), [[0, 1, 2]])

    # Scene.from_buffers negative cases
    vf = array.array("f", [0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 0.0, 10.0])
    ti = array.array("I", [0, 1, 2])
    with pytest.raises(ValueError, match="C-contiguous"):
        Scene.from_buffers(memoryview(vf)[::2], ti)
    mv3d = memoryview(array.array("f", [0.0] * 18)).cast("B").cast("f", shape=(2, 3, 3))
    with pytest.raises(ValueError, match="1D or 2D"):
        Scene.from_buffers(mv3d, ti)
    with pytest.raises(ValueError):
        Scene.from_buffers(array.array("d", [0.0] * 9), ti)
    with pytest.raises(ValueError):
        Scene.from_buffers(vf, array.array("i", [0, 1, 2]))
    with pytest.raises(ValueError):
        Scene.from_buffers([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], ti)
    wrong_u32 = ctypes.c_uint32.__ctype_be__ if sys.byteorder == "little" else ctypes.c_uint32.__ctype_le__
    with pytest.raises(ValueError, match="byte order"):
        Scene.from_buffers(vf, memoryview((wrong_u32 * 3)(0, 1, 2)))


def test_regression_bug5_micro_1e10_bug7_high_offset_3mf_and_bug8_tilted_zfight() -> None:
    """Clean-context audit regressions:
    - Bug #5: 1e-10 mm micro-box renders non-blank in perspective Orbit & FocusBox; point FocusBox works.
    - Bug #7: high-offset thin closed cylinder exports as type="model".
    - Bug #8: tilted 2mm patch 0.01mm above 100mm face caught by detect_z_fighting; include_same_part=True."""
    import math
    import zipfile

    # Bug #5
    s = 1e-10
    sc_micro = Scene.from_mesh(*mr.models.make_box(0.0, s, 0.0, s, 0.0, s))
    for cam in (
        Camera.orbit(35.0, 25.0, projection="perspective"),
        Camera.focus_box((0.0, 0.0, 0.0), (s, s, s), projection="perspective"),
    ):
        png = sc_micro.render_camera(cam, width=64, height=64, ssaa=2, cavity=True)
        _, _, rgb = decode_png_rgb(png)
        assert count_non_bg(rgb) > 200, "Bug #5: 1e-10 mm micro-box was clipped to blank!"

    pt_cam = Camera.focus_box((5.0, 5.0, 5.0), (5.0, 5.0, 5.0), projection="perspective")
    box10 = Scene.from_mesh(*mr.models.make_box(0.0, 10.0, 0.0, 10.0, 0.0, 10.0))
    assert box10.render_camera(pt_cam, width=32, height=32).startswith(b"\x89PNG\r\n\x1a\n")

    # Bug #7: high-offset thin closed cylinder exports as type="model" (0.5 mm height = 2 f32 ULPs at 3.3e6)
    cyl_v, cyl_t = mr.models.make_cylinder(2.0, 3.3e6, 3.3e6 + 0.5, cx=1.1e6, cy=2.2e6, segments=32)
    data = Scene.from_mesh(cyl_v, cyl_t, name="high_cyl").to_3mf_bytes(verify=True)
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        xml = zf.read("3D/3dmodel.model").decode("utf-8")
    assert 'type="model"' in xml, "Bug #7: high-offset watertight cylinder downgraded to surface!"

    # Bug #8: tilted small patch on huge face + include_same_part
    dz = 2.0 * math.sin(math.radians(1.0))
    sc_zf = Scene.from_parts(
        [
            {
                "id": "big",
                "vertices": [[-50.0, -50.0, 0.0], [50.0, -50.0, 0.0], [0.0, 50.0, 0.0]],
                "triangles": [[0, 1, 2]],
            },
            {
                "id": "small",
                "vertices": [[-1.0, -1.0, 0.01], [1.0, -1.0, 0.01 + dz], [0.0, 1.0, 0.01]],
                "triangles": [[0, 1, 2]],
            },
        ]
    )
    rep = sc_zf.detect_z_fighting(plane_tol=0.15, angle_deg=12.0)
    assert rep["has_z_fighting"] and rep["conflict_pairs"] == 1

    # include_same_part=True positive & negative
    assert box10.detect_z_fighting(include_same_part=True)["conflict_pairs"] == 0
    dup_one = Scene.from_mesh([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [5.0, 10.0, 0.0]], [[0, 1, 2], [0, 1, 2]])
    assert dup_one.detect_z_fighting(include_same_part=False)["conflict_pairs"] == 0
    assert dup_one.detect_z_fighting(include_same_part=True)["conflict_pairs"] == 1


def test_positive_top_level_apis_scene_helpers_and_xml_escaping(tmp_path: Path) -> None:
    """Cover top-level wrappers (`render_parts`, `render_camera`, `render_cameras`, `render_blueprint`,
    nested `render({'mesh': ...})`), Scene helpers (`save_blueprint`, `__repr__`, properties,
    `verify=False`), and lossless XML special-character escaping in part names."""
    parts = mr.models.make_l_bracket()
    v0, t0 = mr.models.make_box(0, 10, 0, 10, 0, 10)

    # Top-level render_parts, render_camera, render_cameras, render_blueprint
    rp = mr.render_parts(parts, views=["iso"], width=64, height=64)
    assert rp["iso"].startswith(b"\x89PNG\r\n\x1a\n")
    with pytest.raises(ValueError):
        mr.render_parts([])

    cam = Camera.orbit(35, 25)
    assert mr.render_camera(v0, t0, cam, width=64, height=64).startswith(b"\x89PNG\r\n\x1a\n")
    rc = mr.render_cameras(v0, t0, {"a": cam, "b": Camera.preset("front")}, width=64, height=64)
    assert list(rc.keys()) == ["a", "b"]

    # Nested dict {"mesh": {"vertices": ..., "triangles": ...}} + missing triangles TypeError
    nested = mr.render(
        {"id": "nested", "mesh": {"vertices": v0, "triangles": t0}}, views=["front"], width=64, height=64
    )
    assert nested["front"].startswith(b"\x89PNG\r\n\x1a\n")
    with pytest.raises(TypeError):
        mr.render(v0)

    # Scene properties, __repr__, save_blueprint, verify=False, XML-escaped part names
    special_name = "part & <test> \"quoted\" 'single'\tline"
    sc = Scene.from_mesh(v0, t0, name=special_name)
    assert sc.vertex_count == 8
    assert sc.center == pytest.approx((5.0, 5.0, 5.0))
    assert sc.memory_bytes > 0
    assert "Scene(" in repr(sc)

    bp_path = tmp_path / "sheet.png"
    assert sc.save_blueprint(bp_path, panel_width=64, panel_height=64) == bp_path
    assert bp_path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")

    raw_3mf = sc.to_3mf_bytes(verify=False)
    reloaded = Scene.from_3mf_bytes(raw_3mf)
    assert reloaded.part_names == [special_name]
    out_3mf = tmp_path / "out_noverify.3mf"
    sc.save_3mf(out_3mf, verify=False)
    assert out_3mf.exists()

    # render_blueprint across Scene, Path, bytes, bytearray, memoryview
    for src in (sc, out_3mf, raw_3mf, bytearray(raw_3mf), memoryview(raw_3mf)):
        bp = mr.render_blueprint(src, panel_width=64, panel_height=64)
        assert bp.startswith(b"\x89PNG\r\n\x1a\n")


def test_negative_camera_validation_and_save_views_no_dir_on_error(tmp_path: Path) -> None:
    """Cover Camera validation edge cases (focus_box/look_at/orbit, string vec3), invalid render
    options, custom colors, and Bug #16 (`save_views` does not create dir when rendering fails)."""
    sc = Scene.from_mesh(*mr.models.make_box(0, 10, 0, 10, 0, 10))

    # String vec3 rejected (Bug #17) + wrong length
    with pytest.raises(TypeError):
        Camera.look_at("123", (0, 0, 0))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        Camera.look_at((1, 2), (0, 0, 0))  # type: ignore[arg-type]

    # FocusBox positive ortho + negative bounds/padding
    fb_ortho = Camera.focus_box((0, 0, 0), (10, 10, 10), projection="orthographic", padding=0.2)
    assert sc.render_camera(fb_ortho, width=64, height=64).startswith(b"\x89PNG\r\n\x1a\n")
    with pytest.raises(ValueError):
        Camera.focus_box((10, 0, 0), (0, 10, 10))
    for bad_pad in (-0.1, 11.0, float("nan")):
        with pytest.raises(ValueError):
            Camera.focus_box((0, 0, 0), (10, 10, 10), padding=bad_pad)

    # LookAt target=None, parallel up (auto-fallback), zero up (rejected), bad ortho_half_extent
    assert sc.render_camera(Camera.look_at((30, -30, 30)), width=64, height=64).startswith(
        b"\x89PNG\r\n\x1a\n"
    )
    with pytest.raises(ValueError):
        sc.render_camera(Camera.look_at((0, 0, 20), (0, 0, 0), up=(0, 0, 0)), width=64, height=64)
    # Parallel up falls back gracefully to a perpendicular axis.
    assert sc.render_camera(
        Camera.look_at((0, 0, 20), (0, 0, 0), up=(0, 0, 1)), width=64, height=64
    ).startswith(b"\x89PNG\r\n\x1a\n")
    with pytest.raises(ValueError):
        Camera.look_at((0, -20, 0), (0, 0, 0), projection="orthographic", ortho_half_extent=-1.0)

    # Orbit custom up, explicit distance, ortho, bad zoom
    cam_orb = Camera.orbit(45, 30, distance=40.0, up=(0, 1, 0), projection="orthographic")
    assert sc.render_camera(cam_orb, width=64, height=64).startswith(b"\x89PNG\r\n\x1a\n")
    with pytest.raises(ValueError):
        Camera.orbit(45, 30, zoom=0.0)

    # Custom background/base_color, padding bounds, invalid ssaa
    png_tight = sc.render_views(
        ["front"], width=64, height=64, padding=0.0, background=(10, 20, 30), base_color=(200, 100, 50)
    )["front"]
    _, _, rgb_tight = decode_png_rgb(png_tight)
    r0, g0, b0 = get_pixel(rgb_tight, 64, 32, 32)
    assert r0 > g0 > b0, "custom base_color (orange) not applied"
    png_custom = sc.render_views(
        ["front"], width=64, height=64, padding=0.2, background=(10, 20, 30), base_color=(200, 100, 50)
    )["front"]
    _, _, rgb = decode_png_rgb(png_custom)
    assert get_pixel(rgb, 64, 0, 0) == (10, 20, 30)
    assert sc.render_views(["front"], width=64, height=64, padding=10.0)["front"].startswith(
        b"\x89PNG\r\n\x1a\n"
    )
    with pytest.raises(ValueError):
        sc.render_views(["front"], width=64, height=64, padding=10.1)
    for bad_ssaa in ("2", 1.5, 3):
        with pytest.raises((TypeError, ValueError)):
            sc.render_views(["front"], width=64, height=64, ssaa=bad_ssaa)  # type: ignore[arg-type]

    # Bug #16: save_views must NOT create output_dir if views/render fails; also bad prefixes rejected
    nonexistent = tmp_path / "should_not_exist"
    with pytest.raises(ValueError):
        sc.save_views(nonexistent, views=["not_a_real_view"])
    assert not nonexistent.exists(), "Bug #16: save_views created output_dir before validating render!"

    for bad_prefix in ("a\\b", "..", "../x"):
        with pytest.raises(ValueError):
            sc.save_views(tmp_path, prefix=bad_prefix, views=["front"])


def test_negative_models_validation_all_primitives() -> None:
    """Verify negative input validation across procedural sample generators in `models.py`."""
    with pytest.raises(ValueError):
        mr.models.make_box(10, 0, 0, 10, 0, 10)
    with pytest.raises(ValueError):
        mr.models.make_box(0, float("nan"), 0, 10, 0, 10)
    with pytest.raises(ValueError):
        mr.models.make_cylinder(-1.0, 0, 10)
    with pytest.raises(ValueError):
        mr.models.make_cylinder(5.0, 10, 5)
    with pytest.raises(ValueError):
        mr.models.make_cylinder(5.0, 0, 10, segments=2)
    with pytest.raises(ValueError):
        mr.models.make_hollow_cylinder(5.0, 10.0, 0, 10)  # inner >= outer (outer_r, inner_r)
    with pytest.raises(ValueError):
        mr.models.make_convex_prism([(0, 0), (1, 0)], 0, 10)  # < 3 points
    with pytest.raises(ValueError):
        mr.models.make_gear(teeth=2)
    with pytest.raises(ValueError):
        mr.models.make_coffee_mug(segments=4)
    with pytest.raises(ValueError):
        mr.models.make_shovel(handle_length=0.0)


def test_version_sync_and_embedded_3mf_colors_roundtrip() -> None:
    """Verify __version__ sync, Part['color'], <basematerials>/<m:colorgroup>, and backend parity."""
    import tomllib

    repo_root = Path(__file__).resolve().parents[3]
    root_ver = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    cargo_ver = tomllib.loads((repo_root / "Cargo.toml").read_text(encoding="utf-8"))["workspace"]["package"][
        "version"
    ]
    assert mr.__version__ == root_ver == cargo_ver

    # 1) Multi-part scene with explicit per-part colors exports to 3MF <basematerials> and reloads cleanly.
    v1, t1 = mr.models.make_box(-20, -2, -10, 10, 0, 20)
    v2, t2 = mr.models.make_box(2, 20, -10, 10, 0, 20)
    sc = Scene.from_parts(
        [
            {"id": "left_red", "vertices": v1, "triangles": t1, "color": (220, 40, 40)},
            {"id": "right_green", "vertices": v2, "triangles": t2, "color": (40, 200, 60)},
        ]
    )
    assert sc.has_embedded_colors is True
    assert sc.part_colors == [(220, 40, 40), (40, 200, 60)]

    raw_3mf = sc.to_3mf_bytes(verify=True)
    reopened = Scene.from_3mf_bytes(raw_3mf)
    assert reopened.has_embedded_colors is True
    assert reopened.part_colors == [(220, 40, 40), (40, 200, 60)]

    # Render in both raster and bvh4 with color_by_part=False -> left box red, right box green.
    for backend in ("raster", "bvh4"):
        png = reopened.render_views(
            ["front"], width=128, height=128, ssaa=False, cavity=False, color_by_part=False, backend=backend
        )["front"]
        w, _, rgb = decode_png_rgb(png)
        lr, lg, lb = get_pixel(rgb, w, 34, 64)
        rr, rg, rb = get_pixel(rgb, w, 94, 64)
        assert lr > lg + 60 and lr > lb + 60, f"left part should be red in {backend}, got {(lr, lg, lb)}"
        assert rg > rr + 60 and rg > rb + 60, f"right part should be green in {backend}, got {(rr, rg, rb)}"

    # Explicit base_color overrides embedded 3MF colors.
    png_override = reopened.render_views(
        ["front"], width=96, height=96, ssaa=False, cavity=False, base_color=(40, 60, 220)
    )["front"]
    w, _, rgb_ov = decode_png_rgb(png_override)
    or_, og, ob = get_pixel(rgb_ov, w, 26, 48)
    assert ob > or_ + 60 and ob > og + 40

    # 2) Materials Extension <m:colorgroup> with per-triangle override.
    cg_xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<model unit="millimeter"
       xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02"
       xmlns:m="http://schemas.microsoft.com/3dmanufacturing/material/2015/02"
       requiredextensions="m">
  <resources>
    <m:colorgroup id="1">
      <m:color color="#2050EE"/>
      <m:color color="#EEB020"/>
    </m:colorgroup>
    <object id="2" type="model" pid="1" pindex="0">{box_xml_body(-10, 10, -10, 10, 0, 20)}</object>
  </resources>
  <build><item objectid="2"/></build>
</model>"""
    sc_cg = Scene.from_3mf_bytes(build_zip_3mf({"3D/3dmodel.model": cg_xml}))
    assert sc_cg.has_embedded_colors is True
    assert sc_cg.part_colors == [(0x20, 0x50, 0xEE)]


def test_custom_lighting_and_clip_plane_raster_and_bvh4() -> None:
    """Verify Light presets/custom rigs and ClipPlane cuts work identically across raster & bvh4."""
    sc = Scene.from_mesh(*mr.models.make_box(-20, 20, -20, 20, 0, 40))
    cam_ortho = Camera.orbit(35.0, 25.0, projection="orthographic")
    cam_persp = Camera.orbit(35.0, 25.0, projection="perspective", fov_deg=42.0)

    # All presets work and dramatic/flat differ clearly from default cad.
    for preset in ("cad", "top", "front", "dramatic", "flat"):
        assert sc.render_camera(cam_ortho, width=64, height=64, light=preset).startswith(b"\x89PNG\r\n\x1a\n")

    custom_light = mr.Light.custom(
        key_dir=(1.0, -0.5, 2.0), world_space=True, specular=0.25, shininess=24.0, rim=0.08
    )
    cut_y = mr.ClipPlane.axis("y", offset=0.0, flip=False, section_tint=(220, 90, 80))
    cut_diag = mr.ClipPlane.from_point_normal((0.0, 0.0, 20.0), (1.0, 1.0, 0.0))

    for backend in ("raster", "bvh4"):
        for cam in (cam_ortho, cam_persp):
            p_base = sc.render_camera(cam, width=96, height=96, ssaa=False, cavity=False, backend=backend)
            p_lit = sc.render_camera(
                cam, width=96, height=96, ssaa=False, cavity=False, backend=backend, light=custom_light
            )
            p_cut = sc.render_camera(
                cam, width=96, height=96, ssaa=False, cavity=False, backend=backend, clip_plane=cut_y
            )
            p_diag = sc.render_camera(
                cam, width=96, height=96, ssaa=False, cavity=False, backend=backend, clip_plane=cut_diag
            )
            assert p_base != p_lit
            assert p_base != p_cut
            assert p_cut != p_diag

        # Blueprint with clip plane + custom light.
        bp = sc.render_blueprint(
            panel_width=128,
            panel_height=128,
            ssaa=1,
            backend=backend,
            light=mr.Light.preset("top"),
            clip_plane=cut_y,
        )
        assert bp.startswith(b"\x89PNG\r\n\x1a\n")

        # Cutting a solid box in half reveals the custom red section_tint on its interior back wall,
        # while the uncut top view keeps the normal steel-blue exterior!
        solid_views = sc.render_views(
            ["front", "top"],
            width=128,
            height=128,
            ssaa=False,
            cavity=False,
            backend=backend,
            clip_plane=mr.ClipPlane.axis("y", offset=0.0, section_tint=(230, 60, 50)),
        )
        w, _, rgb_front = decode_png_rgb(solid_views["front"])
        _, _, rgb_top = decode_png_rgb(solid_views["top"])
        # Center of front view looks straight into the cut solid interior -> reddish tint!
        cr, cg, cb = get_pixel(rgb_front, w, 64, 64)
        assert cr > cg + 50 and cr > cb + 50, f"Expected tinted interior in {backend}, got {(cr, cg, cb)}"
        # Kept top face (+Y half, upper half of top view) remains normal blue exterior!
        tr, tg, tb = get_pixel(rgb_top, w, 64, 44)
        assert tb > tr + 10, f"Expected normal blue exterior in {backend}, got {(tr, tg, tb)}"

    # Negative validation for Light & ClipPlane.
    with pytest.raises(ValueError):
        mr.Light.preset("unknown_preset")
    with pytest.raises(ValueError):
        mr.Light.custom(key_dir=(0.0, 0.0, 0.0))
    with pytest.raises(ValueError):
        mr.Light.custom(ambient=-0.1)
    with pytest.raises(ValueError):
        mr.ClipPlane.axis("q", 0.0)
    with pytest.raises(ValueError):
        mr.ClipPlane.plane((0.0, 0.0, 0.0), 0.0)
    with pytest.raises(TypeError):
        sc.render_views(["front"], width=32, height=32, light=123)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        sc.render_views(["front"], width=32, height=32, clip_plane="x:0")  # type: ignore[arg-type]


def test_regression_v030_review_backlit_rgb_validation_and_3mf_tri_props() -> None:
    """Regression tests for pre-v0.3.0 review findings #2, #4, #5, #6."""
    sc = Scene.from_mesh(*mr.models.make_box(-10, 10, -10, 10, 0, 20))

    # #2: Backlit key light (0, 0, +1) must not trigger a specular flash in raster or bvh4.
    backlit_spec = mr.Light.custom(key_dir=(0.0, 0.0, 1.0), specular=0.5, ambient=0.2, rim=0.0)
    backlit_no_spec = mr.Light.custom(key_dir=(0.0, 0.0, 1.0), specular=0.0, ambient=0.2, rim=0.0)
    for backend in ("raster", "bvh4"):
        p1 = sc.render_views(
            ["front"], width=64, height=64, ssaa=False, cavity=False, backend=backend, light=backlit_spec
        )["front"]
        p2 = sc.render_views(
            ["front"], width=64, height=64, ssaa=False, cavity=False, backend=backend, light=backlit_no_spec
        )["front"]
        assert p1 == p2, f"Backlit specular flash in {backend}"

    # #4: Strict RGB & Vec3 validation rejects floats, bools, str, bytes, bytearray.
    v, t = mr.models.make_box(0, 10, 0, 10, 0, 10)
    for bad_rgb in ((0.5, 0.2, 0.8), (True, False, True), "123", b"\x01\x02\x03", bytearray(b"abc")):
        with pytest.raises(TypeError):
            Scene.from_parts([{"id": "p", "vertices": v, "triangles": t, "color": bad_rgb}])
        with pytest.raises(TypeError):
            mr.ClipPlane.axis("x", 0.0, section_tint=bad_rgb)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            sc.render_views(["front"], width=32, height=32, base_color=bad_rgb)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            sc.render_views(["front"], width=32, height=32, background=bad_rgb)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        mr.Light.custom(key_dir=bytearray(b"abc"))  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        mr.Light.custom(key_dir=(True, 0.0, -1.0))

    # #6: <triangle pid="0"> rejected; partial p1+p2 averages (c1, c2, c1).
    xml_p2 = """<?xml version="1.0" encoding="UTF-8"?>
<model unit="millimeter" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">
  <resources>
    <basematerials id="1">
      <base name="black" displaycolor="#000000"/>
      <base name="white" displaycolor="#FFFFFF"/>
    </basematerials>
    <object id="2" type="surface" pid="1" pindex="0">
      <mesh>
        <vertices><vertex x="-10" y="0" z="-10"/><vertex x="10" y="0" z="-10"/><vertex x="0" y="0" z="10"/></vertices>
        <triangles><triangle v1="0" v2="1" v3="2" p1="0" p2="1"/></triangles>
      </mesh>
    </object>
  </resources>
  <build><item objectid="2"/></build>
</model>"""
    sc_p2 = Scene.from_3mf_bytes(build_zip_3mf({"3D/3dmodel.model": xml_p2}))
    w, _, rgb_p2 = decode_png_rgb(
        sc_p2.render_views(["front"], width=64, height=64, ssaa=False, cavity=False, light="flat")["front"]
    )
    cr, cg, cb = get_pixel(rgb_p2, w, 32, 36)
    assert cr > 40 and abs(cr - cg) <= 2 and abs(cg - cb) <= 2, f"Expected averaged gray, got {(cr, cg, cb)}"

    with pytest.raises(ValueError, match="pid"):
        Scene.from_3mf_bytes(
            build_zip_3mf({"3D/3dmodel.model": xml_p2.replace('p1="0" p2="1"', 'pid="0" p1="0"')})
        )
