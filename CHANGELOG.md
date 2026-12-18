# Changelog

All notable changes to `modelator-render` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.3.0] - 2026-12-18

### Added
- **Original pure-Rust CAD typeface (`Modelator Mono`)**: filled cubic-Bézier outline font with pixel-grid hinting and 8-scanline anti-aliasing (Regular + Bold) built directly into `crates/render-core/src/font.rs` with zero third-party font files and zero `fontdue` dependency.
- **Embedded 3MF colors**: streaming parser support for `<basematerials>` (`<base displaycolor="#RRGGBB[AA]"/>`) and Materials Extension `<m:colorgroup>` (`<m:color color="#RRGGBB[AA]"/>`), per-object `pid`/`pindex`, per-triangle `pid`/`p1`/`p2`/`p3`, round-trip `<basematerials>` export, `Scene.has_embedded_colors`, `Scene.part_colors`, and optional `color` in `Part` dicts.
- **Custom lighting (`Light`)**: built-in presets (`cad`, `top`, `front`, `dramatic`, `flat`) and custom camera-space or world-space two-light CAD rigs (`Light.custom(...)`, CLI `--light` / `--light-world`), supported identically in both `raster` and `bvh4`.
- **3D cross-section clip planes (`ClipPlane`)**: world-space axis (`x`/`y`/`z`) and arbitrary plane cutting (`ClipPlane.axis`, `ClipPlane.plane`, `ClipPlane.from_point_normal`, CLI `--clip` / `--section-tint`) with distinct interior backface tinting in both `raster` and `bvh4`.
- **Dual license**: `MIT OR Apache-2.0` (`LICENSE-MIT`, `LICENSE-APACHE`) declared across Cargo and Python manifests.
- **Developer & CI tooling**: GitHub Actions CI (`ci.yml` with `cargo fmt`, `cargo clippy`, `cargo test`, `ruff`, `mypy`, `pytest`, and example smoke runs), `AGENTS.md`, `CONTRIBUTING.md`, `CHANGELOG.md`, and `modelator_render.__version__`.

### Changed
- Reorganized `experiments/` model generators into `examples/models/high_poly/` (Blender SubD scripts + references) and `examples/models/low_poly/` (pure-Python procedural models), removing duplicate rendered PNGs and obsolete pilot clamp drafts.
- Synchronized root `pyproject.toml` and `Cargo.toml` workspace versions (`0.3.0`).
- Added STL/OBJ import roadmap item (`docs/backlog/004-stl-obj-import.md`).

### Removed
- Embedded third-party `DejaVuSansMono` font subsets and the `fontdue` crate dependency.

## [0.2.1] - 2026-12-18

### Added
- PyPI Trusted Publishing job and `sdist` build in `.github/workflows/release.yml`.
- Package metadata (`authors`, `classifiers`, `keywords`, `[project.urls]`) and PyPI-focused `packages/modelator-render/README.md`.

## [0.2.0] - 2026-12-18

### Added
- Agent-facing AXI CLI tool (`modelator-render`) with `inspect`, `blueprint`, `views`, `camera`, and `check` subcommands.
- Installable Agent Skill (`.agents/skills/modelator-render/SKILL.md` + references).
- Cross-platform GitHub Actions release workflow building prebuilt `abi3-py311` wheels for Linux (`x86_64`/`aarch64`), Windows (`x64`), and macOS (`arm64`/`x86_64`).
- Dual pure-Rust rendering backends: fixed-point `26.6` Visibility Buffer SIMD rasterizer (RGSS-4 / SSAA 4×4, meshlets, Early-Z, CAD Cavity) and 4-wide SIMD `BVH4` ray-caster with `O(W)` streaming PNG output.
- Millimeter CAD coordinate grid (`show_grid=True`), 2×2 `render_blueprint` sheets, free cameras (`Camera.look_at`, `orbit`, `focus_box`, `preset`), strict streaming `.3mf` I/O, and 3D coplanar Z-fighting detector.
