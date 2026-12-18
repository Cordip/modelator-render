---
name: modelator-render
description: >-
  Render and visually inspect 3MF assemblies and 3D meshes on CPU using the `modelator-render`
  CLI tool or Python API (no GPU, OpenGL, X11, or Blender required). Use when an agent needs to
  render orthographic blueprints with a millimeter CAD grid, take multi-angle or free-camera
  close-ups of joints/details, check bounding boxes and part counts, audit Z-fighting or backface
  winding, or visually verify generated 3D models.
---

# `modelator-render` — Headless CPU 3D Rendering & Inspection

Use `modelator-render` to render `.3mf` files (or Python mesh arrays) to PNG images on pure CPU and visually inspect geometry, proportions in millimeters, part joints, normals, and Z-fighting.

## 1. Locate or Run the Tool

Prefer the installed CLI binary; fall back to `uv run` or `uvx` if not on `PATH`:

```bash
# 1) Global tool install (recommended):
modelator-render --version

# 2) Inside a uv workspace containing modelator-render:
uv run modelator-render --version

# 3) Install globally as a uv tool from PyPI (no Rust/compiler needed):
uv tool install modelator-render
# Or run ephemerally without installing:
uvx modelator-render --version
# Or from a local checkout (requires Rust >= 1.88):
uv tool install ./packages/modelator-render
```

All commands print compact TOON on `stdout` (exit `0` = ok, `1` = runtime error, `2` = usage/flag error with inline valid flags).

## 2. Standard Visual Inspection Workflow

1. **Inspect geometry & dimensions first** (fast, millisecond-level):
   ```bash
   modelator-render inspect model.3mf --z-fighting
   ```
   Reads exact vertex/triangle/part counts, bounding box (`bounds_min_mm` / `bounds_max_mm`), `extents_mm`, part names, and any coplanar Z-fighting conflicts.

2. **Render a 2×2 engineering blueprint sheet (`FRONT | RIGHT / TOP | ISO`)**:
   ```bash
   modelator-render blueprint model.3mf --out /tmp/blueprint.png
   ```
   - `FRONT`, `RIGHT`, and `TOP` share one exact millimeter scale with a pale CAD coordinate grid (`X=0, Y=0, Z=0` axes + edge rulers) behind the model.
   - Multi-part `.3mf` assemblies preserve embedded 3MF `<basematerials>`/`<m:colorgroup>` colors automatically, or use distinct palette colors when no 3MF colors are present (override with `--color-by-part` / `--no-color-by-part`).

3. **Open the PNG with your image-reading tool** and inspect proportions, alignment, joints, silhouettes, and millimeter coordinates directly against the rulers.

4. **Zoom into specific joints, inspect internal cavities with cross-sections, or adjust lighting**:
   ```bash
   # Frame a 3D bounding box (e.g. a joint or conflict box from `check`):
   modelator-render camera model.3mf --out /tmp/joint.png \
     --mode focus-box --box-min -20,-15,90 --box-max 20,15,120 \
     --az 35 --el 25 --projection ortho --ssaa 2

   # Cross-section cut along Y=0 with distinct interior tint & dramatic raking light:
   modelator-render blueprint model.3mf --out /tmp/section.png \
     --clip y:0 --section-tint 210,120,105 --light dramatic

   # Arbitrary spherical orbit (azimuth/elevation in degrees):
   modelator-render camera model.3mf --out /tmp/hero.png \
     --mode orbit --az 40 --el 25 --projection ortho --width 800 --height 800 --ssaa 4

   # Exact 3D look-at camera:
   modelator-render camera model.3mf --out /tmp/detail.png \
     --mode look-at --pos 120,-180,95 --target 0,0,50 --fov 35
   ```

5. **Render separate standard views** when individual images are needed:
   ```bash
   modelator-render views model.3mf --out /tmp/views/ --views front,right,top,iso --grid
   ```
   Valid view names: `front`, `right`, `top`, `back`, `left`, `bottom`, `iso`, `iso_back`.

## 3. Quality & Geometry Diagnostics

- **Coplanar Z-fighting audit**:
  ```bash
  modelator-render check model.3mf
  # Also check duplicate overlapping faces inside the same part:
  modelator-render check model.3mf --include-same-part
  ```
  When conflicts are found, the output prints a ready-to-run `camera --mode focus-box` command targeting the exact conflict region.
- **Inverted-normal / watertightness check**: Render the same view twice — once normal and once with `--cull` (backface culling). Any missing/disappearing faces with `--cull` indicate inverted triangle winding or open shells.
- **Anti-aliasing & speed tuning**:
  - `--ssaa 1` — fastest draft preview.
  - `--ssaa 2` — default **RGSS-4** (smooth tilted edges, fast).
  - `--ssaa 4` — final hero quality (4×4 = 16 samples/px).
  - `--backend auto` (default) uses the streaming SIMD rasterizer for normal scenes and switches deterministically to the pure-Rust `BVH4` ray-caster for multi-view `>= 8M` triangle scenes; pass `--backend bvh4` explicitly for multi-view renders of dense `>= 5M` triangle meshes.

## 4. Reference & In-Memory Python API

For the complete flag reference and Python recipes (rendering NumPy / `array('f')` / Python lists directly without writing `.3mf` files, or exporting `.3mf`), read [references/cli_and_api.md](./references/cli_and_api.md).
