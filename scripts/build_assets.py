"""Generate local .3mf assets on the user's machine (kept out of Git).

Usage:
    uv run python scripts/build_assets.py                 # build all low_poly models (fast, pure Python)
    uv run python scripts/build_assets.py --all           # build low_poly + high_poly (requires Blender for high_poly)
    uv run python scripts/build_assets.py --high-poly     # build only high_poly via Blender
    uv run python scripts/build_assets.py --all --previews  # also refresh modelator_render previews
"""

from __future__ import annotations

import argparse
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from modelator_render import Camera, Scene, models, render_blueprint

REPO_ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = REPO_ROOT / "assets"
EXPERIMENTS_DIR = REPO_ROOT / "experiments"

HIGH_POLY_JOBS: list[tuple[str, Path, Path]] = [
    (
        "c_clamp",
        EXPERIMENTS_DIR / "pilot_c_clamp" / "blender_bpy_v2" / "build_clamp.py",
        EXPERIMENTS_DIR / "pilot_c_clamp" / "blender_bpy_v2" / "clamp_blender_v2.3mf",
    ),
    (
        "cinema_prime_lens",
        EXPERIMENTS_DIR / "hard_surface_trio" / "cinema_prime_lens" / "build_model.py",
        EXPERIMENTS_DIR / "hard_surface_trio" / "cinema_prime_lens" / "cinema_prime_lens.3mf",
    ),
    (
        "flanged_gate_valve",
        EXPERIMENTS_DIR / "hard_surface_trio" / "flanged_gate_valve" / "build_model.py",
        EXPERIMENTS_DIR / "hard_surface_trio" / "flanged_gate_valve" / "flanged_gate_valve.3mf",
    ),
    (
        "planetary_rover",
        EXPERIMENTS_DIR / "hard_surface_trio" / "planetary_rover" / "build_model.py",
        EXPERIMENTS_DIR / "hard_surface_trio" / "planetary_rover" / "planetary_rover.3mf",
    ),
    (
        "space_trooper",
        EXPERIMENTS_DIR / "miniatures" / "space_trooper" / "build_model.py",
        EXPERIMENTS_DIR / "miniatures" / "space_trooper" / "space_trooper.3mf",
    ),
    (
        "siege_dreadnought",
        EXPERIMENTS_DIR / "miniatures" / "siege_dreadnought" / "build_model.py",
        EXPERIMENTS_DIR / "miniatures" / "siege_dreadnought" / "siege_dreadnought.3mf",
    ),
]

PREVIEW_CAMERAS: dict[str, tuple[str, float, float, float]] = {
    "coffee_mug": ("low_poly", -35.0, 26.0, 0.56),
    "l_bracket": ("low_poly", 42.0, 28.0, 0.56),
    "shovel": ("low_poly", -42.0, 24.0, 0.54),
    "shovel_short": ("low_poly", -42.0, 24.0, 0.54),
    "spur_gear": ("low_poly", -38.0, 34.0, 0.54),
    "c_clamp": ("high_poly", -130.0, 22.0, 0.57),
    "cinema_prime_lens": ("high_poly", 38.0, 22.0, 0.57),
    "flanged_gate_valve": ("high_poly", -48.0, 26.0, 0.56),
    "planetary_rover": ("high_poly", -40.0, 26.0, 0.55),
    "space_trooper": ("high_poly", -126.0, 22.0, 0.56),
    "siege_dreadnought": ("high_poly", -128.0, 24.0, 0.56),
}


def build_low_poly() -> list[Path]:
    """Generate all procedural low-poly .3mf models in pure Python (no Blender required)."""
    builders = {
        "coffee_mug": lambda: Scene.from_parts(models.make_coffee_mug()),
        "l_bracket": lambda: Scene.from_parts(models.make_l_bracket()),
        "shovel": lambda: Scene.from_parts(models.make_shovel(handle_length=240.0)),
        "shovel_short": lambda: Scene.from_parts(models.make_shovel(handle_length=160.0)),
        "spur_gear": lambda: Scene.from_parts(models.make_gear(coplanar_bore=False)),
    }
    outputs: list[Path] = []
    for name, factory in builders.items():
        t0 = time.perf_counter()
        out_path = ASSETS_DIR / "low_poly" / name / f"{name}.3mf"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        scene = factory()
        scene.save_3mf(out_path, verify=True)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        print(
            f"[low_poly]  {name:20s} -> {out_path.relative_to(REPO_ROOT)} "
            f"({scene.triangle_count:,} tris, {out_path.stat().st_size / 1024:.1f} KB, {dt_ms:.0f} ms)"
        )
        outputs.append(out_path)
    return outputs


def find_blender(explicit: str | None) -> Path | None:
    """Locate a Blender executable on Linux, macOS, Windows, or WSL."""
    if explicit:
        p = Path(explicit)
        return p if p.exists() else None
    env_path = os.environ.get("BLENDER_BIN")
    if env_path and Path(env_path).exists():
        return Path(env_path)
    which = shutil.which("blender")
    if which:
        return Path(which)
    candidates = [
        Path("/Applications/Blender.app/Contents/MacOS/Blender"),
        Path("/mnt/c/Program Files/Blender Foundation/Blender 5.3/blender.exe"),
        Path("/mnt/d/SteamLibrary/steamapps/common/Blender/blender.exe"),
        Path("C:/Program Files/Blender Foundation/Blender 5.3/blender.exe"),
    ]
    for cand in candidates:
        if cand.exists():
            return cand
    return None


def _to_blender_path(path: Path, is_windows_exe: bool) -> str:
    if is_windows_exe and sys.platform.startswith("linux"):
        return subprocess.check_output(["wslpath", "-w", str(path.resolve())], text=True).strip()
    return str(path.resolve())


def build_high_poly(blender_bin: Path, timeout_sec: int = 300) -> list[Path]:
    """Generate all high-poly SubD hard-surface .3mf models using Blender."""
    is_win_exe = blender_bin.suffix.lower() == ".exe"
    outputs: list[Path] = []
    for name, script_path, generated_path in HIGH_POLY_JOBS:
        if not script_path.exists():
            raise FileNotFoundError(f"Missing Blender build script: {script_path}")
        t0 = time.perf_counter()
        cmd = [
            str(blender_bin),
            "--background",
            "--factory-startup",
            "--python",
            _to_blender_path(script_path, is_win_exe),
        ]
        # Redirect stdin from DEVNULL so Windows .exe calls under WSL never hang.
        res = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        if res.returncode != 0 or not generated_path.exists():
            raise RuntimeError(
                f"Blender failed building {name} (exit={res.returncode}):\n"
                f"{res.stderr[-1000:] or res.stdout[-1000:]}"
            )
        dst = ASSETS_DIR / "high_poly" / name / f"{name}.3mf"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(generated_path, dst)
        scene = Scene.from_3mf(dst)
        dt_s = time.perf_counter() - t0
        print(
            f"[high_poly] {name:20s} -> {dst.relative_to(REPO_ROOT)} "
            f"({scene.triangle_count:,} tris, {dst.stat().st_size / (1024 * 1024):.2f} MB, {dt_s:.1f} s)"
        )
        outputs.append(dst)
    return outputs


def refresh_previews(built_paths: list[Path]) -> None:
    """Re-render preview_modelator.png and preview_blueprint.png for built models."""
    for model_path in built_paths:
        slug = model_path.stem
        if slug not in PREVIEW_CAMERAS:
            continue
        _, az_deg, el_deg, scale_mult = PREVIEW_CAMERAS[slug]
        asset_dir = model_path.parent
        scene = Scene.from_3mf(model_path)

        bp = render_blueprint(scene, panel_width=512, panel_height=512, show_grid=True, ssaa=2, color_by_part=True)
        (asset_dir / "preview_blueprint.png").write_bytes(bp)

        bmin, bmax = scene.bounds
        cx, cy, cz = (0.5 * (bmin[i] + bmax[i]) for i in range(3))
        dx, dy, dz = scene.extents
        diag = math.sqrt(dx * dx + dy * dy + dz * dz)
        az, el = math.radians(az_deg), math.radians(el_deg)
        dist = diag * 2.2
        eye = (
            cx + dist * math.cos(el) * math.cos(az),
            cy + dist * math.cos(el) * math.sin(az),
            cz + dist * math.sin(el),
        )
        cam = Camera.look_at(eye, (cx, cy, cz), projection="orthographic", ortho_half_extent=diag * scale_mult)
        hero = scene.render_camera(cam, width=768, height=768, ssaa=4, color_by_part=True)
        (asset_dir / "preview_modelator.png").write_bytes(hero)
        print(f"[preview]   {slug:20s} -> updated preview_modelator.png & preview_blueprint.png")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build local .3mf assets for modelator.")
    parser.add_argument("--low-poly", action="store_true", help="Build procedural low-poly .3mf assets (pure Python).")
    parser.add_argument("--high-poly", action="store_true", help="Build SubD high-poly .3mf assets via Blender.")
    parser.add_argument("--all", action="store_true", help="Build both low-poly and high-poly assets.")
    parser.add_argument("--blender", type=str, default=None, help="Explicit path to Blender binary.")
    parser.add_argument("--previews", action="store_true", help="Also regenerate modelator_render previews.")
    args = parser.parse_args()

    do_low = args.low_poly or args.all or (not args.low_poly and not args.high_poly)
    do_high = args.high_poly or args.all

    built: list[Path] = []
    if do_low:
        built.extend(build_low_poly())

    if do_high:
        blender_bin = find_blender(args.blender)
        if blender_bin is None:
            print(
                "Blender binary not found. Install Blender 5.x or pass --blender /path/to/blender "
                "(or set BLENDER_BIN) to build high_poly assets.",
                file=sys.stderr,
            )
            sys.exit(1)
        print(f"Using Blender: {blender_bin}")
        built.extend(build_high_poly(blender_bin))

    if args.previews and built:
        refresh_previews(built)


if __name__ == "__main__":
    main()
