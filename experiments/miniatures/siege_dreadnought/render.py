"""Generate the inspection sheet, hero view and detail cameras from the 3MF."""

from pathlib import Path
import modelator_render as mr
import json
import mmap
import sys
import time

root = Path(__file__).resolve().parent
hero = mr.Camera.look_at((180.7, -300, 243.2), (0, -3, 66), projection="orthographic", ortho_half_extent=91)


def detail(a, b, az, el, pad=0.06):
    return mr.Camera.focus_box(a, b, azimuth_deg=az, elevation_deg=el, projection="orthographic", padding=pad)


def image(s, cam, w=800, h=800, aa=2, cull=False):
    return s.render_camera(cam, width=w, height=h, ssaa=aa, color_by_part=True, backface_culling=cull)


def standard():
    s = mr.Scene.from_3mf(root / "siege_dreadnought.3mf")
    print(s.part_names, s.bounds, s.triangle_count, s.vertex_count, s.memory_bytes, flush=True)
    views = [
        ("iso", hero, 800, 800, 4),
        ("closeup_torso", detail((-33, -25, 78), (33, -8, 137), 12, 12), 1000, 900, 2),
        ("closeup_minigun", detail((-70, -54, 56), (-38, 6, 92), -40, 16), 1000, 850, 2),
        ("closeup_claw_base", detail((4, -36, 2), (66, 0, 85), 28.38, 24.5), 900, 1080, 2),
    ]
    sheet = s.render_blueprint(panel_width=800, panel_height=800, show_grid=True, ssaa=2, color_by_part=True)
    (root / "blueprint.png").write_bytes(sheet)
    for name, *args in views:
        pixels = image(s, *args)
        (root / (name + ".png")).write_bytes(pixels)
        print(name, "culling identical", pixels == image(s, *args, cull=True), flush=True)
    print(
        "blueprint culling identical",
        sheet
        == s.render_blueprint(
            panel_width=800, panel_height=800, show_grid=True, ssaa=2, color_by_part=True, backface_culling=True
        ),
        flush=True,
    )
    print(s.detect_z_fighting(), flush=True)


def benchmark():
    """Load both typed spans directly. Scene.from_buffers exposes one material for the assembly."""
    file = root / "siege_dreadnought_20m.bin"
    meta = json.loads(file.with_suffix(".meta.json").read_text())
    start = time.perf_counter()
    with file.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
        expected_bytes = 12 * (int(meta["vertices"]) + int(meta["triangles"]))
        if len(data) != expected_bytes:
            raise ValueError(
                f"Ultra binary size mismatch: expected {expected_bytes} bytes for "
                f"{meta['vertices']} verts + {meta['triangles']} tris, got {len(data)}"
            )
        offset = 12 * int(meta["vertices"])
        s = mr.Scene.from_buffers(
            memoryview(data)[:offset].cast("f"), memoryview(data)[offset:].cast("I"), name="Siege dreadnought"
        )
        if s.vertex_count != meta["vertices"] or s.triangle_count != meta["triangles"]:
            raise ValueError("Loaded scene counts do not match Ultra metadata")
    load_ms = (time.perf_counter() - start) * 1000
    start = time.perf_counter()
    pixels = s.render_camera(hero, width=800, height=800, ssaa=2, base_color=(157, 174, 197))
    render_ms = (time.perf_counter() - start) * 1000
    (root / "iso_20m.png").write_bytes(pixels)
    camera = detail((-68, -54, 55), (-42, -3, 86), -41, 9, 0.035)
    closeup = s.render_camera(camera, width=700, height=700, ssaa=2, base_color=(157, 174, 197))
    (root / "closeup_20m.png").write_bytes(closeup)
    stats = dict(
        triangles=s.triangle_count,
        vertices=s.vertex_count,
        memory_mb=s.memory_bytes / 1_000_000,
        memory_bytes=s.memory_bytes,
        build_s=meta["build_s"],
        load_ms=load_ms,
        render_iso_ms=render_ms,
    )
    (root / "bench_20m.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(stats, flush=True)


if __name__ == "__main__":
    if "--ultra" in sys.argv:
        benchmark()
    else:
        standard()
