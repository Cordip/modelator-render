"""Agent-ergonomic (AXI) CLI for `modelator-render`.

Installable as a standalone CLI tool (`uv tool install` / `uvx` / `uv run modelator-render`)
or runnable via `python -m modelator_render`.

Output protocol:
  - stdout: compact TOON-formatted structured data, errors, and actionable hints.
  - stderr: unused for normal operation (reserved for unexpected diagnostics).
  - exit codes: 0 = success, 1 = runtime/render error, 2 = usage / unknown flag error.
"""

from __future__ import annotations

import math
import os
import shutil
import sys
import time
from pathlib import Path

from modelator_render import __version__
from modelator_render.camera import ALL_VIEWS, BLUEPRINT_VIEWS, Camera
from modelator_render.options import ClipPlane, Light
from modelator_render.scene import Scene, _atomic_write_bytes

DESCRIPTION = "Fast pure-CPU 3MF & mesh renderer for AI agents (Rust/PyO3, zero GPU/GUI deps)"

COMMANDS: dict[str, str] = {
    "inspect": "Inspect 3MF geometry, bounding box (mm), parts, and memory footprint",
    "blueprint": "Render a 2x2 engineering sheet (FRONT | RIGHT / TOP | ISO) with mm grid",
    "views": "Render one or more standard orthographic/isometric PNG views",
    "camera": "Render a free-angle camera (orbit, look-at, focus-box, or preset)",
    "check": "Audit a 3MF scene for coplanar Z-fighting conflicts and geometry integrity",
}

SUBCOMMAND_HELP: dict[str, str] = {
    "inspect": """command: modelator-render inspect <file.3mf> [flags]
description: Inspect 3MF scene metadata, extents (mm), part names, and optional Z-fighting check
flags:
  --z-fighting            Also run coplanar Z-fighting check
  --plane-tol <float>     Z-fighting plane distance tolerance in mm (default: 0.15)
  --angle-deg <float>     Z-fighting max angle between normals in deg (default: 12.0)
  --include-same-part     Check overlapping triangles inside the same part
  --full                  Show all part names without truncation
examples[2]:
  modelator-render inspect model.3mf
  modelator-render inspect model.3mf --z-fighting --full""",
    "blueprint": """command: modelator-render blueprint <file.3mf> --out <sheet.png> [flags]
description: Render a 2x2 engineering blueprint sheet (FRONT | RIGHT / TOP | ISO) with mm grid
flags:
  --out <path>            Output PNG path (required)
  --panel-width <int>     Per-panel width in px; sheet is 2x wide (default: 640)
  --panel-height <int>    Per-panel height in px; sheet is 2x tall (default: 640)
  --padding <float>       Framing margin in 0.0..10.0 (default: 0.15)
  --ssaa <1|2|4>          Anti-aliasing: 1=off, 2=RGSS-4, 4=4x4 (default: 2)
  --no-grid               Hide millimeter CAD coordinate grid
  --no-labels             Hide quadrant title and dimension badges
  --no-cavity             Disable screen-space CAD cavity shading
  --color-by-part         Force distinct palette colors per part (default: auto if parts > 1 and no 3MF colors)
  --no-color-by-part      Use embedded 3MF colors or single base color
  --cull                  Enable backface culling
  --bg <R,G,B>            Background RGB 0..255 (default: 245,247,250)
  --base-color <R,G,B>    Base material RGB 0..255 (overrides embedded 3MF colors)
  --light <preset|x,y,z>  Lighting preset (cad|top|front|dramatic|flat) or key light vector
  --light-world           Interpret custom --light x,y,z in world space (Z-up)
  --clip <spec>           3D section cut: x:0, y:10:flip, z:-5, or nx,ny,nz,offset
  --section-tint <R,G,B>  RGB tint for interior backfaces revealed by --clip
  --backend <mode>        auto | raster | bvh4 (default: auto)
examples[3]:
  modelator-render blueprint assembly.3mf --out sheet.png
  modelator-render blueprint assembly.3mf --out sheet_hi.png --panel-width 800 --panel-height 800 --ssaa 4
  modelator-render blueprint assembly.3mf --out section.png --clip y:0 --light dramatic""",
    "views": """command: modelator-render views <file.3mf> --out <dir> [flags]
description: Render named standard views (front, right, top, back, left, bottom, iso, iso_back)
flags:
  --out <dir>             Output directory for <prefix><view>.png files (required)
  --views <v1,v2,...>     Comma-separated view names (default: front,right,top,iso)
  --prefix <str>          Filename prefix (default: "")
  --width <int>           Image width in px 1..4096 (default: 800)
  --height <int>          Image height in px 1..4096 (default: 800)
  --padding <float>       Framing margin in 0.0..10.0 (default: 0.15)
  --ssaa <1|2|4>          Anti-aliasing: 1=off, 2=RGSS-4, 4=4x4 (default: 2)
  --grid                  Overlay millimeter CAD grid on orthographic views
  --no-cavity             Disable screen-space CAD cavity shading
  --color-by-part         Force distinct palette colors per part (default: auto if parts > 1 and no 3MF colors)
  --no-color-by-part      Use embedded 3MF colors or single base color
  --cull                  Enable backface culling
  --bg <R,G,B>            Background RGB 0..255
  --base-color <R,G,B>    Base material RGB 0..255
  --light <preset|x,y,z>  Lighting preset (cad|top|front|dramatic|flat) or key light vector
  --light-world           Interpret custom --light x,y,z in world space (Z-up)
  --clip <spec>           3D section cut: x:0, y:10:flip, z:-5, or nx,ny,nz,offset
  --section-tint <R,G,B>  RGB tint for interior backfaces revealed by --clip
  --backend <mode>        auto | raster | bvh4 (default: auto)
examples[2]:
  modelator-render views model.3mf --out renders/
  modelator-render views model.3mf --out renders/ --views front,right,top --grid --clip x:0 --light top""",
    "camera": """command: modelator-render camera <file.3mf> --out <img.png> --mode <mode> [flags]
description: Render a custom free-angle camera (orbit, look-at, focus-box, or preset)
flags:
  --out <path>            Output PNG path (required)
  --mode <mode>           orbit | look-at | focus-box | preset (default: orbit)
  --az <float>            Azimuth degrees for orbit/focus-box (default: 35.0)
  --el <float>            Elevation degrees for orbit/focus-box (default: 25.0)
  --pos <x,y,z>           Camera 3D position for look-at (required when --mode look-at)
  --target <x,y,z>        Look-at / orbit target point (default: model center)
  --up <x,y,z>            Up vector (default: 0,0,1)
  --distance <float>      Explicit distance for orbit (default: auto-fit)
  --zoom <float>          Zoom multiplier for orbit/preset (default: 1.0)
  --box-min <x,y,z>       Focus box min corner in mm (required when --mode focus-box)
  --box-max <x,y,z>       Focus box max corner in mm (required when --mode focus-box)
  --box-padding <float>   Focus box margin in 0.0..10.0 (default: 0.35)
  --preset <name>         Preset name for --mode preset (default: iso)
  --projection <mode>     ortho | persp (default: persp for orbit/look-at/focus-box, ortho for preset)
  --fov <float>           Vertical FOV degrees 1..175 for persp (default: 45.0)
  --ortho-half-extent <f> Explicit orthographic half-extent for look-at
  --near <float>          Explicit near clip plane (>0) or 0 for adaptive (default: 0.0)
  --width <int>           Image width in px 1..4096 (default: 800)
  --height <int>          Image height in px 1..4096 (default: 800)
  --padding <float>       Scene auto-fit margin (default: 0.15)
  --ssaa <1|2|4>          Anti-aliasing: 1=off, 2=RGSS-4, 4=4x4 (default: 2)
  --grid                  Show millimeter CAD grid (orthographic axis presets)
  --no-cavity             Disable screen-space CAD cavity shading
  --color-by-part         Force distinct palette colors per part (default: auto if parts > 1 and no 3MF colors)
  --no-color-by-part      Use embedded 3MF colors or single base color
  --cull                  Enable backface culling
  --bg <R,G,B>            Background RGB 0..255
  --base-color <R,G,B>    Base material RGB 0..255
  --light <preset|x,y,z>  Lighting preset (cad|top|front|dramatic|flat) or key light vector
  --light-world           Interpret custom --light x,y,z in world space (Z-up)
  --clip <spec>           3D section cut: x:0, y:10:flip, z:-5, or nx,ny,nz,offset
  --section-tint <R,G,B>  RGB tint for interior backfaces revealed by --clip
  --backend <mode>        auto | raster | bvh4 (default: auto)
examples[3]:
  modelator-render camera model.3mf --out hero.png --mode orbit --az 40 --el 25 --projection ortho
  modelator-render camera model.3mf --out joint.png --mode focus-box --box-min -20,-15,90 --box-max 20,15,120 --projection ortho
  modelator-render camera model.3mf --out detail.png --mode look-at --pos 120,-160,90 --target 0,0,50 --fov 35""",
    "check": """command: modelator-render check <file.3mf> [flags]
description: Audit a 3MF scene for coplanar Z-fighting conflicts and geometry integrity
flags:
  --plane-tol <float>     Max distance between nearly-coplanar faces in mm (default: 0.15)
  --angle-deg <float>     Max normal angle in degrees (default: 12.0)
  --include-same-part     Also report overlapping triangles within the same part
examples[2]:
  modelator-render check assembly.3mf
  modelator-render check assembly.3mf --plane-tol 0.1 --include-same-part""",
}


class CliUsageError(Exception):
    """Raised on invalid flags, missing required arguments, or bad flag values (exit code 2)."""

    def __init__(self, message: str, help_hint: str | None = None, cmd: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.help_hint = help_hint
        self.cmd = cmd


def _collapse_home(path_str: str) -> str:
    home = str(Path.home())
    if path_str == home:
        return "~"
    if path_str.startswith(home + os.sep):
        return "~" + path_str[len(home) :]
    return path_str


def _resolve_bin_display() -> str:
    argv0 = sys.argv[0] if sys.argv else "modelator-render"
    resolved = shutil.which(argv0) or (str(Path(argv0).resolve()) if Path(argv0).exists() else argv0)
    return _collapse_home(resolved)


def _toon_quote(value: str) -> str:
    if value == "" or any(ch in value for ch in (":", ",", "\n", "\r", '"', "'")):
        escaped = value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
        return f'"{escaped}"'
    return value


def _fmt_vec3(v: tuple[float, float, float]) -> str:
    return f"{v[0]:.3f},{v[1]:.3f},{v[2]:.3f}"


def _parse_vec3_flag(val: str, flag: str, cmd: str) -> tuple[float, float, float]:
    parts = [p.strip() for p in val.split(",")]
    if len(parts) != 3:
        raise CliUsageError(
            f"{flag} expects 3 comma-separated floats (x,y,z), got {val!r}",
            help_hint=f"Example: {flag} 0,0,50",
            cmd=cmd,
        )
    try:
        vec = (float(parts[0]), float(parts[1]), float(parts[2]))
    except ValueError as exc:
        raise CliUsageError(
            f"{flag} contains non-numeric coordinate in {val!r}",
            help_hint=f"Example: {flag} 0,0,50",
            cmd=cmd,
        ) from exc
    if not all(math.isfinite(x) for x in vec):
        raise CliUsageError(
            f"{flag} coordinates must be finite numbers, got {val!r}",
            help_hint=f"Example: {flag} 0,0,50",
            cmd=cmd,
        )
    return vec


def _parse_rgb_flag(val: str, flag: str, cmd: str) -> tuple[int, int, int]:
    parts = [p.strip() for p in val.split(",")]
    if len(parts) != 3:
        raise CliUsageError(
            f"{flag} expects 3 comma-separated integers 0..255 (R,G,B), got {val!r}",
            help_hint=f"Example: {flag} 246,247,249",
            cmd=cmd,
        )
    try:
        rgb = (int(parts[0]), int(parts[1]), int(parts[2]))
    except ValueError as exc:
        raise CliUsageError(
            f"{flag} expects integers 0..255, got {val!r}",
            help_hint=f"Example: {flag} 246,247,249",
            cmd=cmd,
        ) from exc
    if any(c < 0 or c > 255 for c in rgb):
        raise CliUsageError(
            f"{flag} channels must be in 0..255, got {val!r}",
            help_hint=f"Example: {flag} 246,247,249",
            cmd=cmd,
        )
    return rgb


def _parse_int_flag(val: str, flag: str, cmd: str) -> int:
    try:
        return int(val)
    except ValueError as exc:
        raise CliUsageError(f"{flag} expects an integer, got {val!r}", cmd=cmd) from exc


def _parse_float_flag(val: str, flag: str, cmd: str) -> float:
    try:
        f = float(val)
    except ValueError as exc:
        raise CliUsageError(f"{flag} expects a float, got {val!r}", cmd=cmd) from exc
    if not math.isfinite(f):
        raise CliUsageError(f"{flag} must be a finite float, got {val!r}", cmd=cmd)
    return f


def _parse_flags(
    cmd: str,
    raw_args: list[str],
    *,
    value_flags: set[str],
    bool_flags: set[str],
    aliases: dict[str, str] | None = None,
) -> tuple[list[str], dict[str, str], set[str]]:
    """Strict per-subcommand parser that fails loud (exit 2) on unknown flags."""
    aliases = aliases or {}
    positionals: list[str] = []
    values: dict[str, str] = {}
    bools: set[str] = set()
    valid_all = sorted(value_flags | bool_flags | {"--help"})

    i = 0
    while i < len(raw_args):
        tok = raw_args[i]
        if tok in ("-h", "--help"):
            bools.add("--help")
            i += 1
            continue
        if tok == "--":
            positionals.extend(raw_args[i + 1 :])
            break
        if tok.startswith("-") and tok != "-":
            # Allow negative numbers as positional arguments only when not matching a flag,
            # though all vector/number values should follow their flag (e.g. --az -35).
            if "=" in tok:
                flag_name, inline_val = tok.split("=", 1)
                has_inline = True
            else:
                flag_name, inline_val = tok, ""
                has_inline = False

            flag_name = aliases.get(flag_name, flag_name)

            if flag_name in bool_flags:
                if has_inline:
                    raise CliUsageError(
                        f"flag {flag_name} does not take a value",
                        help_hint=f"Pass `{flag_name}` without `=`",
                        cmd=cmd,
                    )
                bools.add(flag_name)
                i += 1
                continue

            if flag_name in value_flags:
                if has_inline:
                    values[flag_name] = inline_val
                    i += 1
                else:
                    if i + 1 >= len(raw_args):
                        raise CliUsageError(
                            f"flag {flag_name} requires a value",
                            help_hint=f"Run `modelator-render {cmd} --help` for usage",
                            cmd=cmd,
                        )
                    values[flag_name] = raw_args[i + 1]
                    i += 2
                continue

            raise CliUsageError(
                f"unknown flag {flag_name} for `{cmd}`",
                help_hint=f"valid flags for `{cmd}`: {', '.join(valid_all)}",
                cmd=cmd,
            )

        positionals.append(tok)
        i += 1

    return positionals, values, bools


def _require_input_file(cmd: str, positionals: list[str]) -> Path:
    if not positionals:
        raise CliUsageError(
            f"missing required <file.3mf> argument for `{cmd}`",
            help_hint=f"Usage: modelator-render {cmd} <file.3mf> ...",
            cmd=cmd,
        )
    if len(positionals) > 1:
        raise CliUsageError(
            f"unexpected extra positional arguments for `{cmd}`: {' '.join(positionals[1:])}",
            help_hint="Pass a single <file.3mf> path; options must use --flag syntax",
            cmd=cmd,
        )
    return Path(positionals[0])


def _parse_light_flag(vals: dict[str, str], bools: set[str], cmd: str) -> Light | None:
    world_space = "--light-world" in bools
    if "--light" not in vals:
        if world_space:
            raise CliUsageError(
                "--light-world requires --light <x,y,z>",
                help_hint="Example: --light 1,-1,2 --light-world",
                cmd=cmd,
            )
        return None
    raw = vals["--light"].strip()
    if "," in raw:
        key_dir = _parse_vec3_flag(raw, "--light", cmd)
        try:
            return Light.custom(key_dir=key_dir, world_space=world_space)
        except ValueError as exc:
            raise CliUsageError(
                str(exc),
                help_hint="Example: --light 1,-1,2",
                cmd=cmd,
            ) from exc
    if world_space:
        raise CliUsageError(
            "--light-world only applies to vector --light <x,y,z>, not named presets",
            help_hint="Use --light 1,-1,2 --light-world or drop --light-world for presets",
            cmd=cmd,
        )
    try:
        return Light.preset(raw)
    except ValueError as exc:
        raise CliUsageError(
            str(exc),
            help_hint="Valid presets: cad, top, front, dramatic, flat",
            cmd=cmd,
        ) from exc


def _parse_clip_flag(vals: dict[str, str], cmd: str) -> ClipPlane | None:
    tint = (
        _parse_rgb_flag(vals["--section-tint"], "--section-tint", cmd) if "--section-tint" in vals else None
    )
    if "--clip" not in vals:
        if tint is not None:
            raise CliUsageError(
                "--section-tint requires --clip <spec>",
                help_hint="Example: --clip y:0 --section-tint 210,120,105",
                cmd=cmd,
            )
        return None
    raw = vals["--clip"].strip()
    if ":" in raw:
        parts = [p.strip() for p in raw.split(":")]
        if len(parts) not in (2, 3):
            raise CliUsageError(
                f"invalid --clip {raw!r}; expected axis:offset or axis:offset:flip",
                help_hint="Example: --clip x:0 or --clip z:25:flip",
                cmd=cmd,
            )
        axis = parts[0].lower()
        if axis not in ("x", "y", "z"):
            raise CliUsageError(
                f"invalid clip axis {axis!r}; expected x, y, or z",
                help_hint="Example: --clip x:0",
                cmd=cmd,
            )
        offset = _parse_float_flag(parts[1], "--clip", cmd)
        flip = False
        if len(parts) == 3:
            if parts[2].lower() in ("flip", "neg", "-", "1", "true"):
                flip = True
            elif parts[2].lower() not in ("pos", "+", "0", "false"):
                raise CliUsageError(
                    f"invalid --clip direction {parts[2]!r}; expected 'flip'",
                    help_hint="Example: --clip y:0:flip",
                    cmd=cmd,
                )
        try:
            return ClipPlane.axis(axis, offset=offset, flip=flip, section_tint=tint)
        except ValueError as exc:
            raise CliUsageError(str(exc), help_hint="Example: --clip x:0", cmd=cmd) from exc
    nums = [p.strip() for p in raw.split(",")]
    if len(nums) != 4:
        raise CliUsageError(
            f"invalid --clip {raw!r}; expected axis:offset[:flip] or nx,ny,nz,offset",
            help_hint="Example: --clip x:0 or --clip 1,0,0,10",
            cmd=cmd,
        )
    try:
        nx, ny, nz, off = (float(nums[0]), float(nums[1]), float(nums[2]), float(nums[3]))
    except ValueError as exc:
        raise CliUsageError(
            f"--clip contains non-numeric value in {raw!r}",
            help_hint="Example: --clip 1,0,0,10",
            cmd=cmd,
        ) from exc
    if not all(math.isfinite(x) for x in (nx, ny, nz, off)):
        raise CliUsageError(
            f"--clip values must be finite numbers, got {raw!r}",
            help_hint="Example: --clip 1,0,0,10",
            cmd=cmd,
        )
    try:
        return ClipPlane.plane((nx, ny, nz), offset=off, section_tint=tint)
    except ValueError as exc:
        raise CliUsageError(str(exc), help_hint="Example: --clip 1,0,0,10", cmd=cmd) from exc


def _resolve_color_by_part(
    scene: Scene,
    bools: set[str],
    cmd: str,
    *,
    has_base_color: bool = False,
) -> bool:
    if "--color-by-part" in bools and "--no-color-by-part" in bools:
        raise CliUsageError(
            "cannot pass both --color-by-part and --no-color-by-part",
            cmd=cmd,
        )
    if "--color-by-part" in bools:
        return True
    if "--no-color-by-part" in bools:
        return False
    if has_base_color or scene.has_embedded_colors:
        return False
    return scene.part_count > 1


def _discover_local_3mf(limit: int = 12) -> tuple[list[Path], int]:
    """Scan current working directory (up to depth 3) for local .3mf models."""
    cwd = Path.cwd()
    found: list[Path] = []
    skip_dirs = {".git", ".venv", "target", "node_modules", "__pycache__", ".pytest_cache"}
    for root, dirs, files in os.walk(cwd):
        rel_root = Path(root).relative_to(cwd)
        depth = len(rel_root.parts)
        dirs[:] = sorted(d for d in dirs if d not in skip_dirs and not d.startswith("."))
        if depth >= 3:
            dirs.clear()
        for fname in sorted(files):
            if fname.lower().endswith(".3mf"):
                found.append(rel_root / fname)
    return found[:limit], len(found)


def _print_home() -> int:
    models, total = _discover_local_3mf()
    lines = [
        f"bin: {_resolve_bin_display()}",
        f"description: {DESCRIPTION}",
    ]
    if total == 0:
        lines.append("models_3mf: 0 .3mf files found in current directory (depth <= 3)")
    else:
        shown = len(models)
        lines.append(f"models_3mf_count: {shown} of {total} total")
        lines.append(f"models_3mf[{shown}]{{path}}:")
        for p in models:
            lines.append(f"  {_toon_quote(str(p))}")
    lines.append(f"commands[{len(COMMANDS)}]{{name,description}}:")
    for name, desc in COMMANDS.items():
        lines.append(f"  {name},{_toon_quote(desc)}")
    lines.append("help[3]:")
    lines.append("  modelator-render inspect <file.3mf>")
    lines.append("  modelator-render blueprint <file.3mf> --out sheet.png")
    lines.append("  modelator-render <command> --help")
    print("\n".join(lines))
    return 0


def _cmd_inspect(raw_args: list[str]) -> int:
    pos, vals, bools = _parse_flags(
        "inspect",
        raw_args,
        value_flags={"--plane-tol", "--angle-deg"},
        bool_flags={"--z-fighting", "--include-same-part", "--full"},
    )
    if "--help" in bools:
        print(SUBCOMMAND_HELP["inspect"])
        return 0
    path = _require_input_file("inspect", pos)
    t0 = time.perf_counter()
    scene = Scene.from_3mf(path)
    load_ms = (time.perf_counter() - t0) * 1000.0
    bmin, bmax = scene.bounds
    names = scene.part_names
    max_names = len(names) if "--full" in bools else 20

    lines = [
        f"file: {_toon_quote(str(path))}",
        f"verts: {scene.vertex_count}",
        f"tris: {scene.triangle_count}",
        f"parts: {scene.part_count}",
        f"embedded_colors: {str(scene.has_embedded_colors).lower()}",
        f"extents_mm: {_fmt_vec3(scene.extents)}",
        f"bounds_min_mm: {_fmt_vec3(bmin)}",
        f"bounds_max_mm: {_fmt_vec3(bmax)}",
        f"center_mm: {_fmt_vec3(scene.center)}",
        f"memory_kb: {scene.memory_bytes / 1024.0:.1f}",
        f"load_ms: {load_ms:.1f}",
    ]
    shown_names = names[:max_names]
    if shown_names:
        lines.append(f"part_names[{len(shown_names)}]{{index,name}}:")
        for idx, nm in enumerate(shown_names):
            lines.append(f"  {idx},{_toon_quote(nm or f'part_{idx}')}")
        if len(names) > max_names:
            lines.append(f"part_names_truncated: showing {max_names} of {len(names)} total")

    if "--z-fighting" in bools:
        plane_tol = _parse_float_flag(vals.get("--plane-tol", "0.15"), "--plane-tol", "inspect")
        angle_deg = _parse_float_flag(vals.get("--angle-deg", "12.0"), "--angle-deg", "inspect")
        rep = scene.detect_z_fighting(
            plane_tol=plane_tol,
            angle_deg=angle_deg,
            include_same_part="--include-same-part" in bools,
        )
        lines.append(f"z_fighting_conflicts: {rep['conflict_pairs']}")
        if rep["bounds"] is not None:
            cmin, cmax = rep["bounds"]
            lines.append(f"z_fighting_bounds_min: {_fmt_vec3(cmin)}")
            lines.append(f"z_fighting_bounds_max: {_fmt_vec3(cmax)}")

    help_lines = [
        f"  modelator-render blueprint {path} --out blueprint.png",
        f"  modelator-render views {path} --out renders/ --views front,right,top,iso",
    ]
    if len(names) > max_names:
        help_lines.append(f"  modelator-render inspect {path} --full")
    lines.append(f"help[{len(help_lines)}]:")
    lines.extend(help_lines)
    print("\n".join(lines))
    return 0


def _cmd_blueprint(raw_args: list[str]) -> int:
    pos, vals, bools = _parse_flags(
        "blueprint",
        raw_args,
        value_flags={
            "--out",
            "--panel-width",
            "--panel-height",
            "--padding",
            "--ssaa",
            "--bg",
            "--base-color",
            "--light",
            "--clip",
            "--section-tint",
            "--backend",
        },
        bool_flags={
            "--no-grid",
            "--no-labels",
            "--no-cavity",
            "--color-by-part",
            "--no-color-by-part",
            "--cull",
            "--light-world",
        },
        aliases={"-o": "--out"},
    )
    if "--help" in bools:
        print(SUBCOMMAND_HELP["blueprint"])
        return 0
    path = _require_input_file("blueprint", pos)
    if "--out" not in vals:
        raise CliUsageError(
            "--out <sheet.png> is required for `blueprint`",
            help_hint=f"modelator-render blueprint {path} --out sheet.png",
            cmd="blueprint",
        )
    out_path = Path(vals["--out"])
    pw = _parse_int_flag(vals.get("--panel-width", "640"), "--panel-width", "blueprint")
    ph = _parse_int_flag(vals.get("--panel-height", "640"), "--panel-height", "blueprint")
    padding = _parse_float_flag(vals.get("--padding", "0.15"), "--padding", "blueprint")
    ssaa = _parse_int_flag(vals.get("--ssaa", "2"), "--ssaa", "blueprint")
    bg = _parse_rgb_flag(vals["--bg"], "--bg", "blueprint") if "--bg" in vals else None
    bc = (
        _parse_rgb_flag(vals["--base-color"], "--base-color", "blueprint") if "--base-color" in vals else None
    )
    backend = vals.get("--backend", "auto")
    light = _parse_light_flag(vals, bools, "blueprint")
    clip_plane = _parse_clip_flag(vals, "blueprint")

    t0 = time.perf_counter()
    scene = Scene.from_3mf(path)
    color_by_part = _resolve_color_by_part(scene, bools, "blueprint", has_base_color=bc is not None)
    png = scene.render_blueprint(
        panel_width=pw,
        panel_height=ph,
        padding=padding,
        ssaa=ssaa,
        color_by_part=color_by_part,
        backface_culling="--cull" in bools,
        show_labels="--no-labels" not in bools,
        show_grid="--no-grid" not in bools,
        cavity="--no-cavity" not in bools,
        background=bg,
        base_color=bc,
        backend=backend,
        light=light,
        clip_plane=clip_plane,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    saved = _atomic_write_bytes(out_path, png)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    print(
        "\n".join(
            [
                f"file: {_toon_quote(str(saved))}",
                f"size_px: {pw * 2}x{ph * 2}",
                f"bytes: {len(png)}",
                f"tris: {scene.triangle_count}",
                f"parts: {scene.part_count}",
                f"elapsed_ms: {elapsed_ms:.1f}",
            ]
        )
    )
    return 0


def _cmd_views(raw_args: list[str]) -> int:
    pos, vals, bools = _parse_flags(
        "views",
        raw_args,
        value_flags={
            "--out",
            "--views",
            "--prefix",
            "--width",
            "--height",
            "--padding",
            "--ssaa",
            "--bg",
            "--base-color",
            "--light",
            "--clip",
            "--section-tint",
            "--backend",
        },
        bool_flags={
            "--grid",
            "--no-cavity",
            "--color-by-part",
            "--no-color-by-part",
            "--cull",
            "--light-world",
        },
        aliases={"-o": "--out"},
    )
    if "--help" in bools:
        print(SUBCOMMAND_HELP["views"])
        return 0
    path = _require_input_file("views", pos)
    if "--out" not in vals:
        raise CliUsageError(
            "--out <dir> is required for `views`",
            help_hint=f"modelator-render views {path} --out renders/",
            cmd="views",
        )
    out_dir = Path(vals["--out"])
    views_str = vals.get("--views", ",".join((*BLUEPRINT_VIEWS, "iso")))
    view_list = [v.strip() for v in views_str.split(",") if v.strip()]
    if not view_list:
        raise CliUsageError(
            "--views cannot be empty",
            help_hint=f"Valid views: {', '.join(ALL_VIEWS)}",
            cmd="views",
        )
    prefix = vals.get("--prefix", "")
    w = _parse_int_flag(vals.get("--width", "800"), "--width", "views")
    h = _parse_int_flag(vals.get("--height", "800"), "--height", "views")
    padding = _parse_float_flag(vals.get("--padding", "0.15"), "--padding", "views")
    ssaa = _parse_int_flag(vals.get("--ssaa", "2"), "--ssaa", "views")
    bg = _parse_rgb_flag(vals["--bg"], "--bg", "views") if "--bg" in vals else None
    bc = _parse_rgb_flag(vals["--base-color"], "--base-color", "views") if "--base-color" in vals else None
    backend = vals.get("--backend", "auto")
    light = _parse_light_flag(vals, bools, "views")
    clip_plane = _parse_clip_flag(vals, "views")

    t0 = time.perf_counter()
    scene = Scene.from_3mf(path)
    color_by_part = _resolve_color_by_part(scene, bools, "views", has_base_color=bc is not None)
    saved = scene.save_views(
        out_dir,
        prefix=prefix,
        views=view_list,
        width=w,
        height=h,
        padding=padding,
        ssaa=ssaa,
        color_by_part=color_by_part,
        backface_culling="--cull" in bools,
        show_grid="--grid" in bools,
        cavity="--no-cavity" not in bools,
        background=bg,
        base_color=bc,
        backend=backend,
        light=light,
        clip_plane=clip_plane,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    lines = [
        f"size_px: {w}x{h}",
        f"tris: {scene.triangle_count}",
        f"elapsed_ms: {elapsed_ms:.1f}",
        f"outputs[{len(saved)}]{{view,path,bytes}}:",
    ]
    for vname, fpath in saved.items():
        lines.append(f"  {vname},{_toon_quote(str(fpath))},{fpath.stat().st_size}")
    print("\n".join(lines))
    return 0


def _cmd_camera(raw_args: list[str]) -> int:
    pos, vals, bools = _parse_flags(
        "camera",
        raw_args,
        value_flags={
            "--out",
            "--mode",
            "--az",
            "--el",
            "--pos",
            "--target",
            "--up",
            "--distance",
            "--zoom",
            "--box-min",
            "--box-max",
            "--box-padding",
            "--preset",
            "--projection",
            "--fov",
            "--ortho-half-extent",
            "--near",
            "--width",
            "--height",
            "--padding",
            "--ssaa",
            "--bg",
            "--base-color",
            "--light",
            "--clip",
            "--section-tint",
            "--backend",
        },
        bool_flags={
            "--grid",
            "--no-cavity",
            "--color-by-part",
            "--no-color-by-part",
            "--cull",
            "--light-world",
        },
        aliases={"-o": "--out"},
    )
    if "--help" in bools:
        print(SUBCOMMAND_HELP["camera"])
        return 0
    path = _require_input_file("camera", pos)
    if "--out" not in vals:
        raise CliUsageError(
            "--out <img.png> is required for `camera`",
            help_hint=f"modelator-render camera {path} --out view.png --mode orbit --az 35 --el 25",
            cmd="camera",
        )
    out_path = Path(vals["--out"])
    mode = vals.get("--mode", "orbit").lower()
    proj_raw = vals.get("--projection")
    if proj_raw is not None:
        proj_map = {
            "ortho": "orthographic",
            "orthographic": "orthographic",
            "persp": "perspective",
            "perspective": "perspective",
        }
        if proj_raw.lower() not in proj_map:
            raise CliUsageError(
                f"invalid --projection {proj_raw!r}; expected ortho or persp",
                cmd="camera",
            )
        proj = proj_map[proj_raw.lower()]
    else:
        proj = "orthographic" if mode == "preset" else "perspective"

    fov = _parse_float_flag(vals.get("--fov", "45.0"), "--fov", "camera")
    if not (0.0 < fov < 180.0):
        raise CliUsageError(
            f"--fov must be strictly between 0 and 180 degrees, got {fov}",
            help_hint="Example: --fov 45",
            cmd="camera",
        )
    near = _parse_float_flag(vals.get("--near", "0.0"), "--near", "camera")
    if near < 0.0:
        raise CliUsageError(
            f"--near must be >= 0 (0 = adaptive), got {near}",
            help_hint="Example: --near 0",
            cmd="camera",
        )

    try:
        if mode == "orbit":
            az = _parse_float_flag(vals.get("--az", "35.0"), "--az", "camera")
            el = _parse_float_flag(vals.get("--el", "25.0"), "--el", "camera")
            target = _parse_vec3_flag(vals["--target"], "--target", "camera") if "--target" in vals else None
            up = _parse_vec3_flag(vals["--up"], "--up", "camera") if "--up" in vals else None
            dist = (
                _parse_float_flag(vals["--distance"], "--distance", "camera")
                if "--distance" in vals
                else None
            )
            zoom = _parse_float_flag(vals.get("--zoom", "1.0"), "--zoom", "camera")
            cam = Camera.orbit(
                az,
                el,
                target=target,
                distance=dist,
                up=up,
                projection=proj,  # type: ignore[arg-type]
                fov_deg=fov,
                zoom=zoom,
                near=near,
            )
        elif mode == "look-at":
            if "--pos" not in vals:
                raise CliUsageError(
                    "--pos <x,y,z> is required when --mode look-at",
                    help_hint=f"modelator-render camera {path} --out view.png --mode look-at --pos 120,-160,90 --target 0,0,50",
                    cmd="camera",
                )
            cpos = _parse_vec3_flag(vals["--pos"], "--pos", "camera")
            target = _parse_vec3_flag(vals["--target"], "--target", "camera") if "--target" in vals else None
            up = _parse_vec3_flag(vals["--up"], "--up", "camera") if "--up" in vals else (0.0, 0.0, 1.0)
            ohe = (
                _parse_float_flag(vals["--ortho-half-extent"], "--ortho-half-extent", "camera")
                if "--ortho-half-extent" in vals
                else None
            )
            cam = Camera.look_at(
                cpos,
                target,
                up=up,
                projection=proj,  # type: ignore[arg-type]
                fov_deg=fov,
                ortho_half_extent=ohe,
                near=near,
            )
        elif mode == "focus-box":
            if "--box-min" not in vals or "--box-max" not in vals:
                raise CliUsageError(
                    "--box-min <x,y,z> and --box-max <x,y,z> are required when --mode focus-box",
                    help_hint=f"modelator-render camera {path} --out joint.png --mode focus-box --box-min -20,-20,80 --box-max 20,20,120",
                    cmd="camera",
                )
            bmin = _parse_vec3_flag(vals["--box-min"], "--box-min", "camera")
            bmax = _parse_vec3_flag(vals["--box-max"], "--box-max", "camera")
            az = _parse_float_flag(vals.get("--az", "35.0"), "--az", "camera")
            el = _parse_float_flag(vals.get("--el", "25.0"), "--el", "camera")
            bpad = _parse_float_flag(vals.get("--box-padding", "0.35"), "--box-padding", "camera")
            cam = Camera.focus_box(
                bmin,
                bmax,
                azimuth_deg=az,
                elevation_deg=el,
                projection=proj,  # type: ignore[arg-type]
                fov_deg=fov,
                padding=bpad,
            )
        elif mode == "preset":
            pname = vals.get("--preset", "iso")
            zoom = _parse_float_flag(vals.get("--zoom", "1.0"), "--zoom", "camera")
            cam = Camera.preset(pname, zoom=zoom)
        else:
            raise CliUsageError(
                f"unknown --mode {mode!r}; expected orbit, look-at, focus-box, or preset",
                cmd="camera",
            )
    except ValueError as exc:
        raise CliUsageError(str(exc), cmd="camera") from exc

    w = _parse_int_flag(vals.get("--width", "800"), "--width", "camera")
    h = _parse_int_flag(vals.get("--height", "800"), "--height", "camera")
    padding = _parse_float_flag(vals.get("--padding", "0.15"), "--padding", "camera")
    ssaa = _parse_int_flag(vals.get("--ssaa", "2"), "--ssaa", "camera")
    bg = _parse_rgb_flag(vals["--bg"], "--bg", "camera") if "--bg" in vals else None
    bc = _parse_rgb_flag(vals["--base-color"], "--base-color", "camera") if "--base-color" in vals else None
    backend = vals.get("--backend", "auto")
    light = _parse_light_flag(vals, bools, "camera")
    clip_plane = _parse_clip_flag(vals, "camera")

    t0 = time.perf_counter()
    scene = Scene.from_3mf(path)
    color_by_part = _resolve_color_by_part(scene, bools, "camera", has_base_color=bc is not None)
    png = scene.render_camera(
        cam,
        width=w,
        height=h,
        padding=padding,
        ssaa=ssaa,
        color_by_part=color_by_part,
        backface_culling="--cull" in bools,
        show_grid="--grid" in bools,
        cavity="--no-cavity" not in bools,
        background=bg,
        base_color=bc,
        backend=backend,
        light=light,
        clip_plane=clip_plane,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    saved = _atomic_write_bytes(out_path, png)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    print(
        "\n".join(
            [
                f"file: {_toon_quote(str(saved))}",
                f"mode: {mode}",
                f"size_px: {w}x{h}",
                f"bytes: {len(png)}",
                f"tris: {scene.triangle_count}",
                f"elapsed_ms: {elapsed_ms:.1f}",
            ]
        )
    )
    return 0


def _cmd_check(raw_args: list[str]) -> int:
    pos, vals, bools = _parse_flags(
        "check",
        raw_args,
        value_flags={"--plane-tol", "--angle-deg"},
        bool_flags={"--include-same-part"},
    )
    if "--help" in bools:
        print(SUBCOMMAND_HELP["check"])
        return 0
    path = _require_input_file("check", pos)
    plane_tol = _parse_float_flag(vals.get("--plane-tol", "0.15"), "--plane-tol", "check")
    angle_deg = _parse_float_flag(vals.get("--angle-deg", "12.0"), "--angle-deg", "check")

    t0 = time.perf_counter()
    scene = Scene.from_3mf(path)
    rep = scene.detect_z_fighting(
        plane_tol=plane_tol,
        angle_deg=angle_deg,
        include_same_part="--include-same-part" in bools,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    if not rep["has_z_fighting"]:
        print(
            "\n".join(
                [
                    f"file: {_toon_quote(str(path))}",
                    f"tris: {scene.triangle_count}",
                    f"parts: {scene.part_count}",
                    "z_fighting: 0 conflicts found",
                    f"elapsed_ms: {elapsed_ms:.1f}",
                ]
            )
        )
        return 0

    lines = [
        f"file: {_toon_quote(str(path))}",
        f"tris: {scene.triangle_count}",
        f"parts: {scene.part_count}",
        f"z_fighting_conflicts: {rep['conflict_pairs']}",
        f"elapsed_ms: {elapsed_ms:.1f}",
    ]
    part_pairs: list[tuple[int, int]] = rep["part_pairs"]
    if part_pairs:
        lines.append(f"part_pairs[{len(part_pairs)}]{{part_a,part_b}}:")
        for pa, pb in part_pairs:
            lines.append(f"  {pa},{pb}")
    if rep["bounds"] is not None:
        cmin, cmax = rep["bounds"]
        lines.append(f"conflict_bounds_min_mm: {_fmt_vec3(cmin)}")
        lines.append(f"conflict_bounds_max_mm: {_fmt_vec3(cmax)}")
        lines.append("help[1]:")
        lines.append(
            f"  modelator-render camera {path} --out zfight_closeup.png "
            f"--mode focus-box --box-min {_fmt_vec3(cmin)} --box-max {_fmt_vec3(cmax)} --projection ortho"
        )
    print("\n".join(lines))
    return 0


def _dispatch(argv: list[str]) -> int:
    if not argv:
        return _print_home()
    cmd = argv[0]
    if cmd in ("-h", "--help"):
        return _print_home()
    if cmd in ("-V", "--version"):
        print(f"modelator-render: {__version__}")
        return 0

    handlers = {
        "inspect": _cmd_inspect,
        "blueprint": _cmd_blueprint,
        "views": _cmd_views,
        "camera": _cmd_camera,
        "check": _cmd_check,
    }
    handler = handlers.get(cmd)
    if handler is None:
        raise CliUsageError(
            f"unknown command {cmd!r}",
            help_hint=f"valid commands: {', '.join(COMMANDS.keys())}",
        )
    return handler(argv[1:])


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    try:
        return _dispatch(args)
    except CliUsageError as exc:
        out = [f"error: {_toon_quote(exc.message)}"]
        if exc.help_hint:
            out.append(f"help: {exc.help_hint}")
        if exc.cmd and exc.cmd in SUBCOMMAND_HELP:
            out.append(SUBCOMMAND_HELP[exc.cmd])
        print("\n".join(out))
        return 2
    except Exception as exc:
        print(f"error: {_toon_quote(str(exc))}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
