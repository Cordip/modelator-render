"""Fair isolated-process benchmark suite for `modelator_render` (§4 of docs/cpu_renderers_concepts.md).

Measures cold Python import, geometry load/ingestion time (separated from procedural generation),
first-render vs steady-state median 1-view, 1-view culled, 4-view (front/right/top/iso), and 2x2
blueprint times, plus scene memory and process peak RSS (`ru_maxrss`) in isolated subprocesses.

Compares internal `modelator_render` backends:
  - `raster`: Fixed-point 26.6 + VisBuf + SIMD RGSS-4 + Meshlets + Tile Early-Z
  - `bvh4`: Pure-Rust 4-wide SIMD BVH4 ray-caster
  - `auto`: Deterministic backend selector

Usage:
    uv run python scripts/benchmark_renderers.py
    uv run python scripts/benchmark_renderers.py --scenes low_poly sphere_28k sphere_306k dense_5m
    uv run python scripts/benchmark_renderers.py --scenes sphere_10m ultra_20m --repeats 3
"""

from __future__ import annotations

import argparse
import array
import json
import math
import mmap
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

try:
    import resource
except ImportError:  # pragma: no cover - Windows fallback
    resource = None  # type: ignore[assignment]

REPO_ROOT = Path(__file__).resolve().parent.parent
EXIT_ASSET_MISSING = 2


def _peak_rss_mb() -> float:
    """Return process peak RSS in MiB (normalized for Linux KiB vs macOS bytes)."""
    if resource is None:
        return 0.0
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
    """Return `(scene, gen_ms, load_ms)` separating procedural mesh synthesis from Scene ingestion."""
    import modelator_render as mr

    gen_ms = 0.0
    if scene_name == "low_poly":
        tg = time.perf_counter()
        parts = mr.models.make_l_bracket()
        gen_ms = (time.perf_counter() - tg) * 1000.0
        t0 = time.perf_counter()
        sc = mr.Scene.from_parts(parts)
        load_ms = (time.perf_counter() - t0) * 1000.0
    elif scene_name == "sphere_28k":
        tg = time.perf_counter()
        v, t = _make_sphere_buffers(120, 120)
        gen_ms = (time.perf_counter() - tg) * 1000.0
        t0 = time.perf_counter()
        sc = mr.Scene.from_buffers(v, t)
        load_ms = (time.perf_counter() - t0) * 1000.0
    elif scene_name == "sphere_306k":
        tg = time.perf_counter()
        v, t = _make_sphere_buffers(240, 640)
        gen_ms = (time.perf_counter() - tg) * 1000.0
        t0 = time.perf_counter()
        sc = mr.Scene.from_buffers(v, t)
        load_ms = (time.perf_counter() - t0) * 1000.0
    elif scene_name == "dense_5m":
        tg = time.perf_counter()
        v, t = _make_sphere_buffers(1000, 2500)
        gen_ms = (time.perf_counter() - tg) * 1000.0
        t0 = time.perf_counter()
        sc = mr.Scene.from_buffers(v, t)
        load_ms = (time.perf_counter() - t0) * 1000.0
    elif scene_name == "sphere_10m":
        tg = time.perf_counter()
        v, t = _make_sphere_buffers(1600, 3125)
        gen_ms = (time.perf_counter() - tg) * 1000.0
        t0 = time.perf_counter()
        sc = mr.Scene.from_buffers(v, t)
        load_ms = (time.perf_counter() - t0) * 1000.0
    elif scene_name == "space_trooper":
        p = REPO_ROOT / "assets" / "high_poly" / "space_trooper" / "space_trooper.3mf"
        if not p.exists():
            raise FileNotFoundError(
                f"{p} not built locally (run `uv run python scripts/build_assets.py --only space_trooper`)"
            )
        t0 = time.perf_counter()
        sc = mr.Scene.from_3mf(p)
        load_ms = (time.perf_counter() - t0) * 1000.0
    elif scene_name == "ultra_20m":
        bin_path = REPO_ROOT / "experiments" / "miniatures" / "siege_dreadnought" / "siege_dreadnought_20m.bin"
        meta_path = bin_path.with_suffix(".meta.json")
        if not bin_path.exists() or not meta_path.exists():
            raise FileNotFoundError(
                f"{bin_path} not built locally (generate with Blender script in "
                "experiments/miniatures/siege_dreadnought/, or use --scenes sphere_10m for procedural 10M)"
            )
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        expected_bytes = 12 * (int(meta["vertices"]) + int(meta["triangles"]))
        offset = 12 * int(meta["vertices"])
        t0 = time.perf_counter()
        with bin_path.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
            if len(data) != expected_bytes:
                raise ValueError(
                    f"Ultra binary size mismatch: expected {expected_bytes} bytes, got {len(data)}"
                )
            with memoryview(data) as mv:
                with mv[:offset].cast("f") as v_view, mv[offset:].cast("I") as t_view:
                    sc = mr.Scene.from_buffers(
                        v_view,
                        t_view,
                        name="Siege dreadnought 20M",
                    )
        load_ms = (time.perf_counter() - t0) * 1000.0
    else:
        raise ValueError(f"Unknown scene '{scene_name}'")
    return sc, gen_ms, load_ms


def _run_worker(
    scene_name: str,
    backend: str,
    repeats: int,
    width: int,
    height: int,
    panel_width: int,
    panel_height: int,
) -> None:
    t_import0 = time.perf_counter()
    import modelator_render as mr  # noqa: F401

    import_ms = (time.perf_counter() - t_import0) * 1000.0
    try:
        sc, gen_ms, load_ms = _load_scene_worker(scene_name)
    except FileNotFoundError as exc:
        print(f"FileNotFoundError: {exc}", file=sys.stderr)
        sys.exit(EXIT_ASSET_MISSING)

    n_rep = max(1, repeats)

    def measure(fn) -> tuple[float, float]:
        t0 = time.perf_counter()
        fn()
        first_ms = (time.perf_counter() - t0) * 1000.0
        samples = []
        for _ in range(n_rep):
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
        )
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
        )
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
        )
    )
    _, med_bp = measure(
        lambda: sc.render_blueprint(
            panel_width=panel_width,
            panel_height=panel_height,
            ssaa=2,
            cavity=True,
            backend=backend,
        )
    )

    result = {
        "scene": scene_name,
        "backend": backend,
        "verts": sc.vertex_count,
        "tris": sc.triangle_count,
        "import_ms": round(import_ms, 2),
        "gen_ms": round(gen_ms, 2),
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
    try:
        sys.path.insert(0, str(REPO_ROOT / "scripts"))
        import build_assets  # type: ignore

        bpath = build_assets.find_blender(None)
        engines["blender"] = str(bpath) if bpath else "not found"
    except Exception:
        engines["blender"] = "not found"
    return engines


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Isolated-process CPU renderer benchmark suite for modelator_render backends"
    )
    parser.add_argument(
        "--scenes",
        nargs="+",
        default=["low_poly", "sphere_28k", "sphere_306k", "dense_5m"],
        help="Scenes to benchmark (low_poly, sphere_28k, sphere_306k, space_trooper, dense_5m, sphere_10m, ultra_20m)",
    )
    parser.add_argument(
        "--backends",
        nargs="+",
        default=["raster", "bvh4"],
        help="Backends to compare (raster, bvh4, auto)",
    )
    parser.add_argument("--width", type=int, default=800)
    parser.add_argument("--height", type=int, default=800)
    parser.add_argument(
        "--panel-width",
        type=int,
        default=None,
        help="Blueprint per-panel width (defaults to --width; total sheet is 2x panel width)",
    )
    parser.add_argument(
        "--panel-height",
        type=int,
        default=None,
        help="Blueprint per-panel height (defaults to --height; total sheet is 2x panel height)",
    )
    parser.add_argument("--repeats", type=int, default=3, help="Measured repeats per median (all workloads)")
    parser.add_argument("--_worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--_scene", default="", help=argparse.SUPPRESS)
    parser.add_argument("--_backend", default="raster", help=argparse.SUPPRESS)
    args = parser.parse_args()

    panel_w = args.panel_width if args.panel_width is not None else args.width
    panel_h = args.panel_height if args.panel_height is not None else args.height

    if args._worker:
        _run_worker(args._scene, args._backend, args.repeats, args.width, args.height, panel_w, panel_h)
        return

    print(
        f"Benchmark resolution: 1v/4v={args.width}x{args.height}, "
        f"blueprint=2x2x({panel_w}x{panel_h}) -> {2 * panel_w}x{2 * panel_h}, "
        f"ssaa=2 (RGSS-4), cavity=True, repeats={max(1, args.repeats)}"
    )
    print(f"Environment tools (info only): {_check_external_engines()}\n")

    rows: list[dict[str, Any]] = []
    failures = 0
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
                "--panel-width",
                str(panel_w),
                "--panel-height",
                str(panel_h),
                "--repeats",
                str(args.repeats),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                err_lines = proc.stderr.strip().splitlines()
                msg = err_lines[-1] if err_lines else f"exit code {proc.returncode}"
                if proc.returncode == EXIT_ASSET_MISSING:
                    print(f"[SKIP] {scene_name} ({backend}): {msg}")
                else:
                    print(f"[FAIL] {scene_name} ({backend}): {msg}", file=sys.stderr)
                    failures += 1
                continue
            out_lines = proc.stdout.strip().splitlines()
            if not out_lines:
                print(f"[FAIL] {scene_name} ({backend}): worker produced empty output", file=sys.stderr)
                failures += 1
                continue
            rows.append(json.loads(out_lines[-1]))

    header = (
        "| Scene | Tris | Backend | Import (ms) | Load (ms) | 1st 1v (ms) | Med 1v (ms) | "
        "1v Cull (ms) | Med 4v (ms) | Blueprint (ms) | Scene (MB) | Peak RSS (MB) |"
    )
    sep = "| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    print(header)
    print(sep)
    for r in rows:
        print(
            f"| `{r['scene']}` | {r['tris']:,} | `{r['backend']}` | "
            f"{r['import_ms']:.1f} | {r['load_ms']:.1f} | {r['first_1v_ms']:.1f} | "
            f"**{r['med_1v_ms']:.1f}** | {r['med_1v_cull_ms']:.1f} | **{r['med_4v_ms']:.1f}** | "
            f"{r['med_bp_ms']:.1f} | {r['scene_mem_mb']:.1f} | {r['peak_rss_mb']:.1f} |"
        )

    if failures > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
