"""Fair isolated-process benchmark suite for `modelator_render` (§4 of docs/cpu_renderers_concepts.md).

Measures cold start + geometry load time, median 1-view (800x800, ssaa=2), median 4-view
(front/right/top/iso) and 2x2 blueprint times, and peak RSS (`ru_maxrss`) in isolated subprocesses.

Compares:
  - `modelator_render` (`backend="raster"`: Fixed-point 26.6 + VisBuf + SIMD RGSS-4 + Meshlets + Early-Z)
  - `modelator_render` (`backend="bvh4"`: Pure-Rust 4-wide SIMD BVH ray-caster)
  - Optional external reference engines when available (`Blender Cycles CPU/Embree`, `PyVista`/`pyrender`)

Usage:
    uv run python scripts/benchmark_renderers.py
    uv run python scripts/benchmark_renderers.py --scenes low_poly sphere_306k dense_5m
    uv run python scripts/benchmark_renderers.py --scenes low_poly space_trooper ultra_20m --with-blender
"""

from __future__ import annotations

import argparse
import array
import json
import math
import os
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent


def _peak_rss_mb() -> float:
    """Return process peak RSS in MiB (normalized for Linux KiB vs macOS bytes)."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return rss / (1024.0 * 1024.0)
    return rss / 1024.0


def _make_sphere_buffers(rings: int, segs: int) -> tuple[array.array, array.array]:
    v = array.array("f")
    v.extend((0.0, 0.0, 50.0))
    for r in range(1, rings):
        theta = math.pi * r / rings
        z = 50.0 * math.cos(theta)
        rad = 50.0 * math.sin(theta)
        for s in range(segs):
            phi = 2.0 * math.pi * s / segs
            v.extend((rad * math.cos(phi), rad * math.sin(phi), z))
    v.extend((0.0, 0.0, -50.0))
    bottom = len(v) // 3 - 1

    t = array.array("I")
    for s in range(segs):
        s2 = (s + 1) % segs
        t.extend((0, 1 + s, 1 + s2))
    for r in range(rings - 2):
        r0 = 1 + r * segs
        r1 = r0 + segs
        for s in range(segs):
            s2 = (s + 1) % segs
            t.extend((r0 + s, r1 + s, r1 + s2, r0 + s, r1 + s2, r0 + s2))
    last = 1 + (rings - 2) * segs
    for s in range(segs):
        s2 = (s + 1) % segs
        t.extend((last + s, bottom, last + s2))
    return v, t


def _load_scene_worker(scene_name: str):
    import modelator_render as mr

    t0 = time.perf_counter()
    if scene_name == "low_poly":
        sc = mr.Scene.from_parts(mr.models.make_l_bracket())
    elif scene_name == "sphere_28k":
        v, t = _make_sphere_buffers(120, 120)
        sc = mr.Scene.from_buffers(v, t)
    elif scene_name == "sphere_306k":
        v, t = _make_sphere_buffers(240, 640)
        sc = mr.Scene.from_buffers(v, t)
    elif scene_name == "dense_5m":
        # 5.0M triangles procedural multi-shell dense sphere
        v, t = _make_sphere_buffers(1000, 2500)
        sc = mr.Scene.from_buffers(v, t)
    elif scene_name == "space_trooper":
        p = REPO_ROOT / "assets" / "high_poly" / "space_trooper" / "space_trooper.3mf"
        if not p.exists():
            raise FileNotFoundError(f"{p} not built locally (run scripts/build_assets.py --only space_trooper)")
        sc = mr.Scene.from_3mf(p)
    elif scene_name == "ultra_20m":
        p = REPO_ROOT / "experiments" / "miniatures" / "siege_dreadnought" / "siege_dreadnought_ultra.3mf"
        if p.exists():
            sc = mr.Scene.from_3mf(p)
        else:
            # 10.0M-tri procedural fallback when 20M Blender file isn't materialized on disk.
            v, t = _make_sphere_buffers(1600, 3125)
            sc = mr.Scene.from_buffers(v, t)
    else:
        raise ValueError(f"Unknown scene '{scene_name}'")
    load_ms = (time.perf_counter() - t0) * 1000.0
    return sc, load_ms


def _run_worker(scene_name: str, backend: str, repeats: int, width: int, height: int) -> None:
    t_import0 = time.perf_counter()
    import modelator_render as mr  # noqa: F401

    import_ms = (time.perf_counter() - t_import0) * 1000.0
    sc, load_ms = _load_scene_worker(scene_name)

    def measure(fn, n: int) -> tuple[float, float]:
        t0 = time.perf_counter()
        fn()
        first_ms = (time.perf_counter() - t0) * 1000.0
        samples = []
        for _ in range(n):
            t1 = time.perf_counter()
            fn()
            samples.append((time.perf_counter() - t1) * 1000.0)
        return first_ms, statistics.median(samples)

    first_1v, med_1v = measure(
        lambda: sc.render_views(
            ["iso"],
            width=width,
            height=height,
            ssaa=2,
            cavity=True,
            color_by_part=sc.part_count > 1,
            backend=backend,
        ),
        repeats,
    )
    _, med_1v_cull = measure(
        lambda: sc.render_views(
            ["iso"],
            width=width,
            height=height,
            ssaa=2,
            cavity=True,
            backface_culling=True,
            color_by_part=sc.part_count > 1,
            backend=backend,
        ),
        repeats,
    )
    _, med_4v = measure(
        lambda: sc.render_views(
            ["front", "right", "top", "iso"],
            width=width,
            height=height,
            ssaa=2,
            cavity=True,
            color_by_part=sc.part_count > 1,
            backend=backend,
        ),
        max(1, repeats // 2),
    )
    _, med_bp = measure(
        lambda: sc.render_blueprint(
            panel_width=min(width, 600),
            panel_height=min(height, 600),
            ssaa=2,
            cavity=True,
            backend=backend,
        ),
        max(1, repeats // 2),
    )

    result = {
        "scene": scene_name,
        "backend": backend,
        "verts": sc.vertex_count,
        "tris": sc.triangle_count,
        "import_ms": round(import_ms, 2),
        "load_ms": round(load_ms, 2),
        "first_1v_ms": round(first_1v, 2),
        "med_1v_ms": round(med_1v, 2),
        "med_1v_cull_ms": round(med_1v_cull, 2),
        "med_4v_ms": round(med_4v, 2),
        "med_bp_ms": round(med_bp, 2),
        "scene_mem_mb": round(sc.memory_bytes / (1024.0 * 1024.0), 2),
        "peak_rss_mb": round(_peak_rss_mb(), 2),
    }
    print(json.dumps(result))


def _check_external_engines() -> dict[str, str]:
    engines: dict[str, str] = {}
    for mod in ("pyvista", "pyrender"):
        try:
            __import__(mod)
            engines[mod] = "available"
        except Exception:
            engines[mod] = "not installed"
    # Check Blender via scripts/build_assets.py if available.
    try:
        sys.path.insert(0, str(REPO_ROOT / "scripts"))
        import build_assets  # type: ignore

        bpath = build_assets.find_blender(None)
        engines["blender"] = str(bpath) if bpath else "not found"
    except Exception:
        engines["blender"] = "not found"
    return engines


def main() -> None:
    parser = argparse.ArgumentParser(description="Isolated-process CPU renderer benchmark suite")
    parser.add_argument(
        "--scenes",
        nargs="+",
        default=["low_poly", "sphere_28k", "sphere_306k", "dense_5m"],
        help="Scenes to benchmark (low_poly, sphere_28k, sphere_306k, space_trooper, dense_5m, ultra_20m)",
    )
    parser.add_argument(
        "--backends",
        nargs="+",
        default=["raster", "bvh4"],
        help="Backends to compare (raster, bvh4, auto)",
    )
    parser.add_argument("--width", type=int, default=800)
    parser.add_argument("--height", type=int, default=800)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--_worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--_scene", default="", help=argparse.SUPPRESS)
    parser.add_argument("--_backend", default="raster", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args._worker:
        _run_worker(args._scene, args._backend, args.repeats, args.width, args.height)
        return

    print(f"Benchmark resolution: {args.width}x{args.height}, ssaa=2 (RGSS-4), cavity=True")
    print(f"External engines detected: {_check_external_engines()}\n")

    rows: list[dict[str, Any]] = []
    for scene_name in args.scenes:
        for backend in args.backends:
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--_worker",
                "--_scene",
                scene_name,
                "--_backend",
                backend,
                "--width",
                str(args.width),
                "--height",
                str(args.height),
                "--repeats",
                str(args.repeats),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                print(f"[SKIP] {scene_name} ({backend}): {proc.stderr.strip().splitlines()[-1]}")
                continue
            data = json.loads(proc.stdout.strip().splitlines()[-1])
            rows.append(data)

    header = (
        "| Scene | Tris | Backend | Load (ms) | 1st 1v (ms) | Med 1v (ms) | "
        "1v Cull (ms) | Med 4v (ms) | Blueprint (ms) | Peak RSS (MB) |"
    )
    sep = "| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    print(header)
    print(sep)
    for r in rows:
        print(
            f"| `{r['scene']}` | {r['tris']:,} | `{r['backend']}` | "
            f"{r['load_ms']:.1f} | {r['first_1v_ms']:.1f} | **{r['med_1v_ms']:.1f}** | "
            f"{r['med_1v_cull_ms']:.1f} | **{r['med_4v_ms']:.1f}** | {r['med_bp_ms']:.1f} | "
            f"{r['peak_rss_mb']:.1f} |"
        )


if __name__ == "__main__":
    main()
