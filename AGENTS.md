# AGENTS.md — `modelator-render`

Guide for AI coding agents working in this repository.

## Repository Layout (Dual Workspace: Cargo + uv)

- `crates/render-core/` — Pure-Rust CPU rendering core (`modelator-render-core`, **0 C/C++ deps, 0 PyO3 deps**):
  - `src/math.rs`, `src/mesh.rs`, `src/camera.rs`, `src/threemf.rs`
  - `src/rasterizer.rs`, `src/tile_rast.rs`, `src/simd_rast.rs`, `src/meshlet.rs`, `src/bvh.rs`
  - `src/grid.rs`, `src/font.rs` (original filled-Bézier outline font — zero third-party font files), `src/png_stream.rs`
- `packages/modelator-render/` — PyO3 (`abi3-py311`) Python package + CLI:
  - `src/lib.rs` — Thin PyO3 bindings releasing the GIL (`py.allow_threads`) on all heavy operations
  - `python/modelator_render/` — Typed Python wrapper (`Scene`, `Camera`, `Light`, `ClipPlane`, `models`, `cli`, `_native.pyi`, `py.typed`)
  - `tests/` — `test_render.py` and `test_cli.py` (positive, edge, negative, and backend-parity tests)
- `.agents/skills/modelator-render/` — Agent Skill (`SKILL.md` + `references/cli_and_api.md`)
- `examples/` — Runnable Python API examples (`01_quickstart_blueprint.py`..`04_benchmark.py`) and model source generators (`examples/models/low_poly/`, `examples/models/high_poly/`)
- `assets/` — Curated visual showcase (`low_poly/`, `high_poly/`) with `preview_*.png` and per-asset `README.md` (**no `.3mf` files tracked in Git**)
- `scripts/` — `build_assets.py` (local `.3mf` builder) and `benchmark_renderers.py`
- `docs/` — `api_integration.md`, `cpu_renderers_concepts.md`, `project_spec.md`, `backlog/`, `prompts/`

## Standard Commands

```bash
# Build native extension & sync Python environment (rebuilds Rust automatically on changes)
uv sync

# Rust core tests, formatting, and lints
cargo test -p modelator-render-core
cargo fmt --all -- --check
cargo clippy -p modelator-render-core --all-targets -- -D warnings

# Python tests, lints, and static type checks
uv run --no-sync pytest -v
uv run --no-sync ruff check packages/modelator-render examples/*.py scripts
uv run --no-sync ruff format --check packages/modelator-render examples/*.py scripts
uv run --no-sync mypy packages/modelator-render/python examples/*.py

# CLI & local low-poly asset smoke check
uv run --no-sync modelator-render --version
uv run --no-sync python scripts/build_assets.py --low-poly
```

## Hard Invariants (Do Not Violate)

1. **Zero C/C++ or GUI dependencies** in `crates/render-core`: no OpenGL, Vulkan, X11, EGL, or third-party font binaries.
2. **Backend parity**: `raster` and `bvh4` must produce consistent results for geometry, embedded 3MF colors, `Light`, `ClipPlane`, `show_grid`, and `cavity`.
3. **Determinism & bounded memory**: multi-threaded rendering must be thread-count deterministic; high-resolution output (up to `4096×4096`) must stay `O(W)` streaming memory.
4. **No `.3mf` binaries in Git**: `*.3mf` and `out_renders/` are gitignored; generate locally with `scripts/build_assets.py`.
5. **Version & typing sync**: keep `Cargo.toml` (`[workspace.package].version`) and root `pyproject.toml` (`[project].version`) identical, and keep `_native.pyi` in sync with `packages/modelator-render/src/lib.rs`.
6. **README style**: keep comparison tables equal-sized without redundant captions under images, and do not add unverified performance claim blocks to `README.md`.
7. **License**: all new source code is dual-licensed under `MIT OR Apache-2.0`.
