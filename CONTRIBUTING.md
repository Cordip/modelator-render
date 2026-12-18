# Contributing to `modelator-render`

Contributions are welcome! This repository is a **Dual Workspace** (`Cargo workspace` + `uv workspace`) licensed under **MIT OR Apache-2.0**.

## Prerequisites

- **Rust ≥ 1.88** (`rustup` + `cargo`) with `rustfmt` and `clippy` components
- **`uv` ≥ 0.4** (manages Python ≥ 3.11 and dev dependencies automatically)
- System C linker (`build-essential` on Debian/Ubuntu, Xcode CLT on macOS, or VS Build Tools on Windows)

## Local Setup

```bash
git clone https://github.com/Cordip/modelator-render.git
cd modelator-render
uv sync
```

`uv sync` automatically creates `.venv`, installs dev tools (`pytest`, `ruff`, `mypy`), and builds the native Rust PyO3 extension (`modelator_render._native`) via `maturin`.

## Quality Checks Before Opening a PR

Run the exact same checks that `.github/workflows/ci.yml` executes:

```bash
# Rust core formatting, lints, and unit tests
cargo fmt --all -- --check
cargo clippy -p modelator-render-core --all-targets -- -D warnings
cargo test -p modelator-render-core

# Python extension tests, lints, and type checks
uv sync
uv run --no-sync pytest -v
uv run --no-sync ruff check packages/modelator-render examples/*.py scripts
uv run --no-sync ruff format --check packages/modelator-render examples/*.py scripts
uv run --no-sync mypy packages/modelator-render/python examples/*.py
```

## Architecture & Coding Rules

1. **Pure Rust core (`crates/render-core`)**: zero C/C++ dependencies and zero PyO3 imports. Keep rendering deterministic across thread counts and strictly `O(W)` memory for high-resolution streaming PNG output.
2. **Backend parity**: any new rendering feature (e.g., lighting, clip planes, materials) must work consistently in both `raster` and `bvh4` backends.
3. **No binary `.3mf` files in Git**: `*.3mf` files are gitignored and generated locally via `uv run python scripts/build_assets.py`.
4. **Typed Python surface**: update `packages/modelator-render/python/modelator_render/_native.pyi` whenever adding or modifying PyO3 signatures.

## Release Checklist

1. Bump the version in both `Cargo.toml` (`[workspace.package].version`) and root `pyproject.toml` (`[project].version`).
2. Update `CHANGELOG.md` with the new version and date.
3. Run all CI checks locally and commit to `main`.
4. Create and push an annotated tag `vX.Y.Z`:
   ```bash
   git tag -a v0.3.0 -m "Release v0.3.0"
   git push origin main v0.3.0
   ```
   GitHub Actions (`release.yml`) will automatically test, build cross-platform `abi3-py311` wheels + `sdist`, publish a GitHub Release with `SHA256SUMS.txt`, and publish to PyPI via Trusted Publishing.

## Licensing

By submitting a contribution, you agree that your work will be dual-licensed under `MIT OR Apache-2.0` (`LICENSE-MIT` and `LICENSE-APACHE`).
