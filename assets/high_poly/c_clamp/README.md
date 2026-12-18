# Чугунная струбцина (Heavy-Duty C-Clamp)

> **High-Poly · Инструмент** · [Скрипт генерации](../../../experiments/pilot_c_clamp/blender_bpy_v2/build_clamp.py) · [Раздел `high_poly`](../README.md) · [Каталог всех ассетов](../../README.md)

Литая SubD-рама с вогнутыми галтелями без сырых Boolean-стыков, трапецеидальный винт, шарнирная пята и вороток в муфте с фаской.

| Параметр | Значение |
| :--- | :--- |
| **Габариты (X × Y × Z)** | `101.6 × 23.4 × 149.9 мм` |
| **Детали (5)** | `Cast frame`, `Lead screw`, `Swivel pad`, `Cross drilled hub`, `Sliding handle` |
| **Вершины / Треугольники** | `123 688` / `247 364` |

Сборка `.3mf` локально: `uv run python scripts/build_assets.py --high-poly`

## Сравнение рендера (одинаковая камера и палитра)

| Blender 5.3 (Cycles CPU) | `modelator_render` (Rust CPU, SSAA 4×4) |
| :---: | :---: |
| <img src="preview_blender.png" width="360" alt="c_clamp — Blender 5.3 Cycles"><br><sub>Blender 5.3 Cycles (3-точечный студийный свет)</sub> | <img src="preview_modelator.png" width="360" alt="c_clamp — modelator_render"><br><sub>`modelator_render` (Rust CPU, SSAA 4×4)</sub> |

## Чертёж 2×2 с координатной сеткой (`render_blueprint`)

<img src="preview_blueprint.png" width="740" alt="c_clamp — Blueprint 2x2">
