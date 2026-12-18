"""Example 4: Reproducible latency and process memory benchmark.

Measures both cold load + render (end-to-end) and warm compiled-Scene render times
with identical warmup and measurement parameters, plus real process peak RSS.

Run with:
    uv run python examples/04_benchmark.py
"""

from __future__ import annotations

import array
import statistics
import sys
import time
from pathlib import Path

try:
    import resource
except ImportError:  # Windows
    resource = None  # type: ignore[assignment]

import modelator_render as mr
from modelator_render import Camera, Scene

ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"


def _process_peak_rss_mib() -> float | None:
    if resource is None:
        return None
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS (XNU) reports bytes; Linux reports KiB.
    if sys.platform == "darwin":
        return raw / (1024.0 * 1024.0)
    return raw / 1024.0


def main() -> None:
    print("=== Sample .3mf Models (3 views 512x512, RGSS-4 ssaa=2, color_by_part=True) ===")
    cam_orbit = Camera.orbit(35.0, 25.0)
    for name in ("shovel", "l_bracket", "coffee_mug", "spur_gear"):
        path = ASSETS_DIR / "low_poly" / name / f"{name}.3mf"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            factory = {
                "shovel": lambda: Scene.from_parts(mr.models.make_shovel(240.0)),
                "l_bracket": lambda: Scene.from_parts(mr.models.make_l_bracket()),
                "coffee_mug": lambda: Scene.from_parts(mr.models.make_coffee_mug()),
                "spur_gear": lambda: Scene.from_parts(mr.models.make_gear(coplanar_bore=False)),
            }[name]
            factory().save_3mf(path, verify=True)
        # Cold end-to-end (file parse + 3-view render)
        t0 = time.perf_counter()
        mr.render_3mf(path, views=["front", "right", "top"], width=512, height=512, color_by_part=True)
        dt_cold = (time.perf_counter() - t0) * 1000

        scene = Scene.from_3mf(path)
        # Matching warmup
        scene.render_views(["front", "right", "top"], width=512, height=512, color_by_part=True)
        scene.render_camera(cam_orbit, width=512, height=512, color_by_part=True)
        scene.render_blueprint(panel_width=512, panel_height=512, color_by_part=True, show_grid=True)

        n_runs = 25
        times_3 = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            scene.render_views(["front", "right", "top"], width=512, height=512, color_by_part=True)
            times_3.append((time.perf_counter() - t0) * 1000.0)
        dt_3 = statistics.median(times_3)

        times_cam = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            scene.render_camera(cam_orbit, width=512, height=512, color_by_part=True)
            times_cam.append((time.perf_counter() - t0) * 1000.0)
        dt_cam = statistics.median(times_cam)

        times_bp = []
        for _ in range(10):
            t0 = time.perf_counter()
            scene.render_blueprint(panel_width=512, panel_height=512, color_by_part=True, show_grid=True)
            times_bp.append((time.perf_counter() - t0) * 1000.0)
        dt_bp = statistics.median(times_bp)

        print(
            f"  {name:16s} ({scene.triangle_count:4d} tris, {scene.memory_bytes / 1024:5.1f} KB) | "
            f"cold={dt_cold:5.2f} ms | warm 3-views={dt_3:5.2f} ms | "
            f"free-cam={dt_cam:5.2f} ms | 2x2 grid sheet={dt_bp:5.2f} ms"
        )

    # High-poly watertight UV sphere (28,560 non-degenerate triangles)
    v, t = mr.models.make_sphere(50.0, rings=120, segments=120)
    vf = array.array("f", (c for p in v for c in p))
    ti = array.array("I", (i for tri in t for i in tri))

    t0 = time.perf_counter()
    sphere_scene = Scene.from_mesh(vf, ti)
    dt_load = (time.perf_counter() - t0) * 1000

    sphere_scene.render_views(["front", "right", "top"], width=512, height=512, backface_culling=False)
    t0 = time.perf_counter()
    for _ in range(10):
        sphere_scene.render_views(["front", "right", "top"], width=512, height=512, backface_culling=False)
    dt_sphere_2sided = (time.perf_counter() - t0) * 1000 / 10

    sphere_scene.render_views(["front", "right", "top"], width=512, height=512, backface_culling=True)
    t0 = time.perf_counter()
    for _ in range(10):
        sphere_scene.render_views(["front", "right", "top"], width=512, height=512, backface_culling=True)
    dt_sphere_culled = (time.perf_counter() - t0) * 1000 / 10

    raw_3mf = sphere_scene.to_3mf_bytes(verify=False)
    t0 = time.perf_counter()
    for _ in range(5):
        Scene.from_3mf_bytes(raw_3mf)
    dt_3mf_parse = (time.perf_counter() - t0) * 1000 / 5

    rss_mib = _process_peak_rss_mib()
    print(
        f"\n=== High-Poly Sphere ({sphere_scene.triangle_count} tris, "
        f"scene_mem={sphere_scene.memory_bytes / 1024:.1f} KiB, 3mf={len(raw_3mf) / 1024:.1f} KiB) ==="
    )
    print(f"  buffer load               : {dt_load:.2f} ms")
    print(f"  3MF parse                 : {dt_3mf_parse:.2f} ms")
    print(f"  3-views 512 (two-sided)   : {dt_sphere_2sided:.2f} ms")
    print(f"  3-views 512 (backface)    : {dt_sphere_culled:.2f} ms")
    if rss_mib is not None:
        print(f"  Process peak RSS          : {rss_mib:.2f} MiB (shared process)")


if __name__ == "__main__":
    main()
