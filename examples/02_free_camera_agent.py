"""Example 2: Free camera rendering for AI agent inspection scripts.

Demonstrates how an AI agent can position a camera anywhere in 3D space:
- ``Camera.look_at(position, target, fov_deg=...)`` for exact 3D placement
- ``Camera.orbit(azimuth_deg, elevation_deg, ...)`` for spherical angles around the model
- ``Camera.focus_box(box_min, box_max, ...)`` to zoom directly into a part joint / buffer zone
- ``Camera.preset("front" | "right" | "top" | "iso")`` for CAD projections

Run with:
    uv run python examples/02_free_camera_agent.py
"""

from __future__ import annotations

import time
from pathlib import Path

from modelator_render import Camera, Scene, models

ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"
OUT_DIR = Path(__file__).resolve().parent.parent / "out_renders" / "02_free_camera"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    shovel_path = ASSETS_DIR / "low_poly" / "shovel" / "shovel.3mf"
    if shovel_path.exists():
        scene = Scene.from_3mf(shovel_path)
    else:
        scene = Scene.from_parts(models.make_shovel(240.0))
    print(f"Loaded: {scene}")
    print(f"Bounds: min={scene.bounds[0]}, max={scene.bounds[1]}")

    # Define arbitrary free cameras as an AI agent would during iterative model inspection:
    cameras = {
        # Exact 3D world position + target with perspective projection:
        "hero_perspective": Camera.look_at(
            position=(220, -300, 260),
            target=(0, 0, 160),
            fov_deg=42.0,
            projection="perspective",
        ),
        # Low dramatic angle looking upward from near the blade tip:
        "low_angle": Camera.look_at(
            position=(-130, -180, 35),
            target=(0, 0, 120),
            fov_deg=50.0,
            projection="perspective",
        ),
        # Close-up focused specifically on the blade-to-handle joint buffer zone!
        "joint_closeup": Camera.focus_box(
            box_min=(-18, -18, 78),
            box_max=(18, 18, 122),
            azimuth_deg=35.0,
            elevation_deg=20.0,
            projection="perspective",
            fov_deg=38.0,
            padding=0.35,
        ),
        # Opposite side of the same joint in orthographic projection (zero perspective distortion):
        "joint_ortho_back": Camera.focus_box(
            box_min=(-18, -18, 78),
            box_max=(18, 18, 122),
            azimuth_deg=215.0,
            elevation_deg=15.0,
            projection="orthographic",
            padding=0.35,
        ),
        # Spherical orbit views around the entire shovel:
        "orbit_az30_el25": Camera.orbit(azimuth_deg=30.0, elevation_deg=25.0, fov_deg=45.0),
        "orbit_az135_el35": Camera.orbit(azimuth_deg=135.0, elevation_deg=35.0, fov_deg=45.0),
        "orbit_top_down": Camera.orbit(azimuth_deg=0.0, elevation_deg=80.0, fov_deg=45.0),
        # Standard engineering view mixed into the same batch:
        "cad_front": Camera.preset("front"),
    }

    t0 = time.perf_counter()
    shots = scene.render_cameras(
        cameras,
        width=512,
        height=512,
        color_by_part=True,
    )
    dt_ms = (time.perf_counter() - t0) * 1000

    for name, png_bytes in sorted(shots.items()):
        out_path = OUT_DIR / f"{name}.png"
        out_path.write_bytes(png_bytes)
        print(f"  saved {out_path.name:24s} ({len(png_bytes):6d} bytes)")

    print(f"\nRendered {len(shots)} custom camera views in {dt_ms:.2f} ms -> {OUT_DIR}")


if __name__ == "__main__":
    main()
