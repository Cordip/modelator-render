"""Example 1: Engineering 3-view blueprint rendering (Front / Right / Top + 2x2 sheet with mm grid).

Run with:
    uv run python examples/01_quickstart_blueprint.py
"""

from __future__ import annotations

import time
from pathlib import Path

from modelator_render import BLUEPRINT_VIEWS, Scene, models

ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"
OUT_DIR = Path(__file__).resolve().parent.parent / "out_renders" / "01_blueprints"


def _ensure_low_poly_assets() -> list[Path]:
    found = sorted(ASSETS_DIR.rglob("*.3mf"))
    if found:
        return found
    builders = {
        "coffee_mug": lambda: Scene.from_parts(models.make_coffee_mug()),
        "l_bracket": lambda: Scene.from_parts(models.make_l_bracket()),
        "shovel": lambda: Scene.from_parts(models.make_shovel(240.0)),
        "shovel_short": lambda: Scene.from_parts(models.make_shovel(160.0)),
        "spur_gear": lambda: Scene.from_parts(models.make_gear(coplanar_bore=False)),
    }
    generated = []
    for name, factory in builders.items():
        p = ASSETS_DIR / "low_poly" / name / f"{name}.3mf"
        p.parent.mkdir(parents=True, exist_ok=True)
        factory().save_3mf(p, verify=True)
        generated.append(p)
    return generated


def main() -> None:
    model_files = _ensure_low_poly_assets()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for model_path in model_files:
        t0 = time.perf_counter()
        scene = Scene.from_3mf(model_path)
        t_load = (time.perf_counter() - t0) * 1000

        # 1. Three separate orthographic engineering projections with millimeter grid:
        t1 = time.perf_counter()
        views = scene.render_views(
            views=BLUEPRINT_VIEWS,  # ("front", "right", "top")
            width=512,
            height=512,
            color_by_part=True,
            show_grid=True,
        )
        t_views = (time.perf_counter() - t1) * 1000

        stem = model_path.stem
        for view_name, png_bytes in views.items():
            (OUT_DIR / f"{stem}_{view_name}.png").write_bytes(png_bytes)

        # 2. Combined 2x2 blueprint contact sheet (Front | Right / Top | Iso + CAD grid):
        t2 = time.perf_counter()
        sheet_png = scene.render_blueprint(
            views=("front", "right", "top", "iso"),
            panel_width=512,
            panel_height=512,
            color_by_part=True,
            show_labels=True,
            show_grid=True,
        )
        t_sheet = (time.perf_counter() - t2) * 1000
        (OUT_DIR / f"{stem}_blueprint.png").write_bytes(sheet_png)

        print(
            f"{model_path.name:18s} | {scene.triangle_count:4d} tris | "
            f"load={t_load:5.2f} ms | 3-views={t_views:5.2f} ms | "
            f"2x2 sheet={t_sheet:5.2f} ms | mem={scene.memory_bytes / 1024:.1f} KB"
        )

    print(f"\nSaved blueprint renders to: {OUT_DIR}")


if __name__ == "__main__":
    main()
