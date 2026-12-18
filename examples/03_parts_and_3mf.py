"""Example 3: Simple functional API matching the team specification.

Shows:
- ``render(mesh, views)`` -> ``dict[str, bytes]``
- ``render_parts([(v, t), ...], color_by_part=True)``
- ``Scene.from_3mf_bytes(raw_bytes)`` and ``Scene.to_3mf_bytes(verify=True)``
- Comparing two versions ("Укороти черенок на треть") in the EXACT SAME shared world scale!

Run with:
    uv run python examples/03_parts_and_3mf.py
"""

from __future__ import annotations

from pathlib import Path

import modelator_render as mr
from modelator_render import Camera, Scene

OUT_DIR = Path(__file__).resolve().parent.parent / "out_renders" / "03_spec_workflow"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Spec-style dict call: render(mesh, views) -> map<view, PNG>
    verts, tris = mr.models.make_box(-40, 40, -25, 25, 0, 60)
    box_pngs = mr.render({"vertices": verts, "triangles": tris}, ["front", "right", "top"], show_grid=True)
    for view, data in box_pngs.items():
        (OUT_DIR / f"box_{view}.png").write_bytes(data)

    # 2. Multi-part shovel before and after "Укороти черенок на треть":
    s1 = Scene.from_parts(mr.models.make_shovel(handle_length=240.0))
    s2 = Scene.from_parts(mr.models.make_shovel(handle_length=160.0))

    # Export with round-trip verification (EXPORT_FAILED check from project_spec.md):
    raw_v1 = s1.to_3mf_bytes(verify=True)
    raw_v2 = s2.to_3mf_bytes(verify=True)

    # Re-open from bytes and render BOTH versions in one shared scale using union bounds:
    r1 = Scene.from_3mf_bytes(raw_v1)
    r2 = Scene.from_3mf_bytes(raw_v2)

    min1, max1 = r1.bounds
    min2, max2 = r2.bounds
    u_min = tuple(min(a, b) for a, b in zip(min1, min2, strict=True))
    u_max = tuple(max(a, b) for a, b in zip(max1, max2, strict=True))
    u_center = tuple((a + b) * 0.5 for a, b in zip(u_min, u_max, strict=True))
    u_half = max(b - a for a, b in zip(u_min, u_max, strict=True)) * 0.5 * 1.15

    shared_cameras = {
        "front": Camera.look_at(
            position=(u_center[0], u_center[1] - 1000.0, u_center[2]),
            target=u_center,
            projection="orthographic",
            ortho_half_extent=u_half,
        ),
        "right": Camera.look_at(
            position=(u_center[0] + 1000.0, u_center[1], u_center[2]),
            target=u_center,
            projection="orthographic",
            ortho_half_extent=u_half,
        ),
        "top": Camera.look_at(
            position=(u_center[0], u_center[1], u_center[2] + 1000.0),
            target=u_center,
            up=(0.0, 1.0, 0.0),
            projection="orthographic",
            ortho_half_extent=u_half,
        ),
    }

    pngs_v1 = r1.render_cameras(shared_cameras, width=512, height=512, color_by_part=True, show_grid=True)
    pngs_v2 = r2.render_cameras(shared_cameras, width=512, height=512, color_by_part=True, show_grid=True)

    for view, data in pngs_v1.items():
        (OUT_DIR / f"shovel_v1_{view}.png").write_bytes(data)
    for view, data in pngs_v2.items():
        (OUT_DIR / f"shovel_v2_{view}.png").write_bytes(data)

    print(f"Exported verified v1 3MF: {len(raw_v1)} bytes | v2 3MF: {len(raw_v2)} bytes")
    print(f"Rendered both versions in identical world scale (half_extent={u_half:.1f} mm) -> {OUT_DIR}")


if __name__ == "__main__":
    main()
