# Инженерный уголок (L-Bracket)

> **Low-Poly · Машиностроение** · [Скрипт генерации](../../../packages/modelator-render/python/modelator_render/models.py) · [Раздел `low_poly`](../README.md) · [Каталог всех ассетов](../../README.md)

Монтажный уголок с ребром жёсткости и двумя установочными бобышками.

| Параметр | Значение |
| :--- | :--- |
| **Габариты (X × Y × Z)** | `90.0 × 70.0 × 85.0 мм` |
| **Детали (5)** | `None`, `None`, `None`, `None`, `None` |
| **Вершины / Треугольники** | `106` / `192` |

Сборка `.3mf` локально: `uv run python scripts/build_assets.py --low-poly`

## Сравнение рендера (одинаковая камера и палитра)

| Blender 5.3 (Cycles CPU) | `modelator_render` (Rust CPU, SSAA 4×4) |
| :---: | :---: |
| <img src="preview_blender.png" width="360" alt="l_bracket — Blender 5.3 Cycles"><br><sub>Blender 5.3 Cycles (3-точечный студийный свет)</sub> | <img src="preview_modelator.png" width="360" alt="l_bracket — modelator_render"><br><sub>`modelator_render` (Rust CPU, SSAA 4×4)</sub> |

## Чертёж 2×2 с координатной сеткой (`render_blueprint`)

<img src="preview_blueprint.png" width="740" alt="l_bracket — Blueprint 2x2">
