# modelator-render

Fast, low-memory **pure-CPU** `.3mf` and triangle mesh renderer for Python and AI agents, powered by Rust (`modelator-render-core`) and PyO3 (`abi3-py311`). Works with zero GPU, OpenGL, X11, EGL, Blender, third-party font files, or Python runtime dependencies.

## Highlights

- **Engineering CAD blueprints**: orthographic `front`, `right`, `top`, `iso` views sharing one exact millimeter scale, plus a 2×2 `render_blueprint` sheet with automatic millimeter coordinate grid (`X=0, Y=0, Z=0` axes + edge rulers) and an original pure-Rust filled-Bézier outline font.
- **Free agent cameras, custom lighting & cross-sections**: `Camera.look_at`, `Camera.orbit`, `Camera.focus_box`, `Camera.preset`, studio/custom `Light` rigs, and 3D `ClipPlane` section cuts with interior backface shading.
- **Dual pure-Rust backends**: streaming SIMD Visibility-Buffer rasterizer (fixed-point `26.6`, RGSS-4 / 4×4 SSAA, meshlets, Early-Z, CAD Cavity) + pure-Rust 4-wide SIMD `BVH4` ray-caster for multi-million-triangle meshes (`O(W)` streaming PNG output).
- **Strict 3MF I/O, embedded colors & geometry audit**: streaming `.3mf` import/export (`verify=True` round-trip checks), `<basematerials>` + `<m:colorgroup>` embedded color support, and 3D coplanar Z-fighting detector (`Scene.detect_z_fighting`).
- **Built-in CLI & Agent Skill**: installable as a standalone `modelator-render` CLI tool with compact TOON output for autonomous agents.

## Installation

```bash
# As a Python library (zero runtime dependencies):
uv pip install modelator-render
# or: pip install modelator-render

# As a standalone CLI tool:
uv tool install modelator-render

# Or run once without installing:
uvx modelator-render --version
```

## Quick Start (Python)

```python
import modelator_render as mr

scene = mr.Scene.from_parts(mr.models.make_l_bracket())
scene.save_blueprint(
    "blueprint.png",
    panel_width=640,
    panel_height=640,
    show_grid=True,
    light=mr.Light.preset("dramatic"),
    clip_plane=mr.ClipPlane.axis("y", offset=0.0),
)

cam = mr.Camera.orbit(azimuth_deg=35, elevation_deg=25, projection="orthographic")
png_bytes = scene.render_camera(cam, width=800, height=800, ssaa=2, color_by_part=True)
```

## Quick Start (CLI)

```bash
modelator-render inspect model.3mf --z-fighting
modelator-render blueprint model.3mf --out sheet.png --clip y:0 --light dramatic
modelator-render views model.3mf --out renders/ --views front,right,top,iso --grid
modelator-render camera model.3mf --out joint.png --mode focus-box --box-min -20,-15,90 --box-max 20,15,120 --projection ortho
```

## Documentation & License

- Repository & visual Blender Cycles comparisons: <https://github.com/Cordip/modelator-render>
- Full API integration guide: <https://github.com/Cordip/modelator-render/blob/main/docs/api_integration.md>
- Agent Skill (`SKILL.md`): <https://github.com/Cordip/modelator-render/blob/main/.agents/skills/modelator-render/SKILL.md>
- Dual-licensed under **MIT OR Apache-2.0**.
