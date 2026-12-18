"""Generate local .3mf assets on the user's machine (kept out of Git).

Usage:
    uv run python scripts/build_assets.py                 # build all low_poly models (fast, pure Python)
    uv run python scripts/build_assets.py --all           # build low_poly + high_poly (requires Blender for high_poly)
    uv run python scripts/build_assets.py --high-poly     # build only high_poly via Blender
    uv run python scripts/build_assets.py --only space_trooper siege_dreadnought
    uv run python scripts/build_assets.py --all --previews  # also refresh modelator_render previews
"""

from __future__ import annotations

import argparse
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from modelator_render import Camera, Scene, models, render_blueprint

REPO_ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = REPO_ROOT / "assets"
EXPERIMENTS_DIR = REPO_ROOT / "experiments"

LOW_POLY_BUILDERS = {
    "coffee_mug": lambda: Scene.from_parts(models.make_coffee_mug()),
    "l_bracket": lambda: Scene.from_parts(models.make_l_bracket()),
    "shovel": lambda: Scene.from_parts(models.make_shovel(handle_length=240.0)),
    "shovel_short": lambda: Scene.from_parts(models.make_shovel(handle_length=160.0)),
    "spur_gear": lambda: Scene.from_parts(models.make_gear(coplanar_bore=False)),
}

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


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        try:
            f = os.fdopen(fd, "wb")
        except BaseException:
            os.close(fd)
            raise
        with f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def build_low_poly(only: set[str] | None = None) -> list[Path]:
    """Generate procedural low-poly .3mf models in pure Python (no Blender required)."""
    outputs: list[Path] = []
    for name, factory in LOW_POLY_BUILDERS.items():
        if only is not None and name not in only:
            continue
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


def _resolve_executable(raw: str) -> Path | None:
    """Resolve an explicit path or command name into an absolute Path (never loses './')."""
    p = Path(raw)
    if p.exists():
        return p.resolve()
    which = shutil.which(raw)
    if which:
        return Path(which).resolve()
    return None


def find_blender(explicit: str | None) -> Path | None:
    """Locate a Blender executable on Linux, macOS, Windows, or WSL (returns absolute Path)."""
    if explicit:
        return _resolve_executable(explicit)
    env_path = os.environ.get("BLENDER_BIN")
    if env_path:
        resolved = _resolve_executable(env_path)
        if resolved is not None:
            return resolved
    which = shutil.which("blender")
    if which:
        return Path(which).resolve()
    candidates = [
        Path("/Applications/Blender.app/Contents/MacOS/Blender"),
        Path("/mnt/c/Program Files/Blender Foundation/Blender 5.3/blender.exe"),
        Path("/mnt/d/SteamLibrary/steamapps/common/Blender/blender.exe"),
        Path("C:/Program Files/Blender Foundation/Blender 5.3/blender.exe"),
    ]
    for cand in candidates:
        if cand.exists():
            return cand.resolve()
    return None


def _to_blender_path(path: Path, is_windows_exe: bool) -> str:
    if is_windows_exe and sys.platform.startswith("linux"):
        return subprocess.check_output(["wslpath", "-w", str(path.resolve())], text=True).strip()
    return str(path.resolve())


def build_high_poly(
    blender_bin: Path,
    timeout_sec: int = 300,
    only: set[str] | None = None,
) -> list[Path]:
    """Generate high-poly SubD hard-surface .3mf models using Blender with verified atomic publish."""
    blender_abs = blender_bin.resolve()
    is_win_exe = blender_abs.suffix.lower() == ".exe"
    outputs: list[Path] = []
    # Strip ULTRA_20M so inherited environment variables cannot redirect siege_dreadnought away from .3mf.
    clean_env = os.environ.copy()
    clean_env.pop("ULTRA_20M", None)

    for name, script_path, generated_path in HIGH_POLY_JOBS:
        if only is not None and name not in only:
            continue
        if not script_path.exists():
            raise FileNotFoundError(f"Missing Blender build script: {script_path}")

        # Remove any stale intermediate output so we can prove this run produced a fresh archive.
        if generated_path.exists():
            generated_path.unlink()

        t0 = time.perf_counter()
        cmd = [
            str(blender_abs),
            "--background",
            "--factory-startup",
            "--python-exit-code",
            "1",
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
            env=clean_env,
            check=False,
        )
        if res.returncode != 0 or not generated_path.exists():
            raise RuntimeError(
                f"Blender failed building {name} (exit={res.returncode}, "
                f"output_exists={generated_path.exists()}):\n"
                f"{res.stderr[-1000:] or res.stdout[-1000:]}"
            )

        dst = ASSETS_DIR / "high_poly" / name / f"{name}.3mf"
        dst.parent.mkdir(parents=True, exist_ok=True)
        # Stage to a temp file next to dst, validate BEFORE replacing any existing valid dst!
        fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.name}.", suffix=".tmp", dir=dst.parent)
        os.close(fd)
        tmp_dst = Path(tmp_name)
        try:
            shutil.copy2(generated_path, tmp_dst)
            scene = Scene.from_3mf(tmp_dst)
            os.replace(tmp_dst, dst)
        except BaseException:
            try:
                tmp_dst.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        finally:
            try:
                generated_path.unlink(missing_ok=True)
            except OSError:
                pass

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
        _atomic_write_bytes(asset_dir / "preview_blueprint.png", bp)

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
        _atomic_write_bytes(asset_dir / "preview_modelator.png", hero)
        print(f"[preview]   {slug:20s} -> updated preview_modelator.png & preview_blueprint.png")


def main() -> None:
    all_names = set(LOW_POLY_BUILDERS) | {name for name, _, _ in HIGH_POLY_JOBS}
    parser = argparse.ArgumentParser(description="Build local .3mf assets for modelator.")
    parser.add_argument("--low-poly", action="store_true", help="Build procedural low-poly .3mf assets (pure Python).")
    parser.add_argument("--high-poly", action="store_true", help="Build SubD high-poly .3mf assets via Blender.")
    parser.add_argument("--all", action="store_true", help="Build both low-poly and high-poly assets.")
    parser.add_argument("--only", nargs="+", metavar="NAME", help="Build only the specified asset name(s).")
    parser.add_argument("--blender", type=str, default=None, help="Explicit path to Blender binary.")
    parser.add_argument("--previews", action="store_true", help="Also regenerate modelator_render previews.")
    args = parser.parse_args()

    only: set[str] | None = None
    if args.only:
        unknown = set(args.only) - all_names
        if unknown:
            parser.error(f"Unknown asset name(s): {', '.join(sorted(unknown))}")
        only = set(args.only)

    if only is not None:
        do_low = bool(only & set(LOW_POLY_BUILDERS))
        do_high = bool(only & {name for name, _, _ in HIGH_POLY_JOBS})
    else:
        do_low = args.low_poly or args.all or (not args.low_poly and not args.high_poly)
        do_high = args.high_poly or args.all

    built: list[Path] = []
    if do_low:
        built.extend(build_low_poly(only=only))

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
        built.extend(build_high_poly(blender_bin, only=only))

    if args.previews and built:
        refresh_previews(built)


if __name__ == "__main__":
    main()
