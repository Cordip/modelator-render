# modelator-render

Fast, low-memory CPU `.3mf` and triangle mesh renderer for Python powered by Rust (`modelator-render-core`) and PyO3 (`abi3-py311`).

- Orthographic CAD blueprint views (`front`, `right`, `top`, `iso`, 2×2 `render_blueprint`) with automatic millimeter coordinate grid
- Free agent cameras (`Camera.look_at`, `Camera.orbit`, `Camera.focus_box`, `Camera.preset`)
- RGSS-4 and 4×4 SSAA anti-aliasing with fixed stack-tile memory
- Streaming 3MF I/O (`f32` geometry + names, `verify=True` round-trip checks) and 3D coplanar Z-fighting detector (`Scene.detect_z_fighting`)

See the repository root [README.md](../../README.md) for workspace setup and examples.
