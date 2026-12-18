# `modelator-render` — Full CLI Flag Reference & Python API Recipes

## Coordinate System & Conventions

- Right-handed Cartesian, **Z-up**, units in **millimeters** (`.3mf` files in `inch`/`cm`/`m`/`micron` are converted automatically to mm on load).
- Standard views:
  - `front`: looks along `+Y` (horizontal `+X`, vertical `+Z`)
  - `right`: looks along `-X` (horizontal `+Y`, vertical `+Z`)
  - `top`: looks along `-Z` (horizontal `+X`, vertical `+Y`)
  - `back`, `left`, `bottom`, `iso`, `iso_back`
- `modelator-render <command> --help` prints focused help for any subcommand.

---

## CLI Subcommands Quick Reference

### `inspect`
```bash
modelator-render inspect <file.3mf> [--z-fighting] [--plane-tol 0.15] [--angle-deg 12.0] [--include-same-part] [--full]
```

### `blueprint`
```bash
modelator-render blueprint <file.3mf> --out <sheet.png> \
  [--panel-width 640] [--panel-height 640] [--padding 0.15] [--ssaa 1|2|4] \
  [--no-grid] [--no-labels] [--no-cavity] [--color-by-part | --no-color-by-part] \
  [--cull] [--bg R,G,B] [--base-color R,G,B] \
  [--light cad|top|front|dramatic|flat|x,y,z] [--light-world] \
  [--clip x:0|y:10:flip|nx,ny,nz,offset] [--section-tint R,G,B] [--backend auto|raster|bvh4]
```

### `views`
```bash
modelator-render views <file.3mf> --out <dir> \
  [--views front,right,top,iso] [--prefix ""] [--width 800] [--height 800] \
  [--padding 0.15] [--ssaa 1|2|4] [--grid] [--no-cavity] \
  [--color-by-part | --no-color-by-part] [--cull] \
  [--bg R,G,B] [--base-color R,G,B] \
  [--light cad|top|front|dramatic|flat|x,y,z] [--light-world] \
  [--clip x:0|y:10:flip|nx,ny,nz,offset] [--section-tint R,G,B] [--backend auto|raster|bvh4]
```

### `camera`
```bash
modelator-render camera <file.3mf> --out <img.png> \
  --mode orbit|look-at|focus-box|preset \
  [--az 35] [--el 25] [--pos x,y,z] [--target x,y,z] [--up 0,0,1] \
  [--distance D] [--zoom 1.0] [--box-min x,y,z] [--box-max x,y,z] [--box-padding 0.35] \
  [--preset iso] [--projection ortho|persp] [--fov 45] [--ortho-half-extent H] [--near 0] \
  [--width 800] [--height 800] [--padding 0.15] [--ssaa 1|2|4] \
  [--grid] [--no-cavity] [--color-by-part | --no-color-by-part] [--cull] \
  [--bg R,G,B] [--base-color R,G,B] \
  [--light cad|top|front|dramatic|flat|x,y,z] [--light-world] \
  [--clip x:0|y:10:flip|nx,ny,nz,offset] [--section-tint R,G,B] [--backend auto|raster|bvh4]
```

### `check`
```bash
modelator-render check <file.3mf> [--plane-tol 0.15] [--angle-deg 12.0] [--include-same-part]
```

---

## In-Memory Python API Recipes (No Temp `.3mf` Needed)

When an agent is generating geometry in Python (`list`, `array.array`, `memoryview`, or `numpy.ndarray`), load directly into `Scene` once and render multiple views/cameras with zero disk overhead:

```python
from pathlib import Path
import modelator_render as mr

# 1) Multi-part assembly with optional embedded 3MF colors:
scene = mr.Scene.from_parts([
    {"id": "base", "vertices": base_verts, "triangles": base_tris, "color": (72, 130, 196)},
    {"id": "arm",  "vertices": arm_verts,  "triangles": arm_tris,  "color": (220, 120, 72)},
])

# 2) Blueprint 2x2 sheet with mm grid, custom lighting, and cross-section clip plane:
scene.save_blueprint(
    "/tmp/blueprint_section.png",
    panel_width=640,
    panel_height=640,
    ssaa=2,
    color_by_part=False,  # use embedded 3MF colors
    light=mr.Light.preset("dramatic"),
    clip_plane=mr.ClipPlane.axis("y", offset=0.0, section_tint=(210, 120, 105)),
)

# 3) Zoom into a joint bounding box:
cam = mr.Camera.focus_box((-20, -15, 90), (20, 15, 120), azimuth_deg=35, elevation_deg=25, projection="orthographic")
Path("/tmp/joint.png").write_bytes(scene.render_camera(cam, width=800, height=800, ssaa=2, color_by_part=True))

# 4) Fast typed buffer ingestion (float32 vertices, uint32 triangles — zero Python list overhead):
# scene = mr.Scene.from_buffers(verts_f32, tris_u32, name="dense_mesh")

# 5) Check Z-fighting and export verified .3mf:
report = scene.detect_z_fighting()
if not report["has_z_fighting"]:
    scene.save_3mf("/tmp/assembly.3mf", verify=True)
```

---

## Troubleshooting

- **Command not found (`modelator-render`)**: Run via `uv run modelator-render ...` inside the repo, or install globally with `uv tool install ./packages/modelator-render` (ensure `~/.local/bin` is on `PATH`).
- **Missing Rust toolchain during `uv tool install`**: Install Rust ≥ 1.88 via `rustup` (`https://rustup.rs/`).
- **Large dense meshes (`>= 5M` tris)**: Reuse one `Scene` across views (or pass `--backend bvh4` for multi-view renders); memory stays bounded (`O(W)` streaming PNG output).
