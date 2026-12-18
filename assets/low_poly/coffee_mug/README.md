# Кружка с ручкой (Coffee Mug)

> **Low-Poly · Бытовой объект** · [Скрипт генерации](../../../packages/modelator-render/python/modelator_render/models.py) · [Раздел `low_poly`](../README.md) · [Каталог всех ассетов](../../README.md)

Полая цилиндрическая кружка с изогнутой замкнутой ручкой.

| Параметр | Значение |
| :--- | :--- |
| **Габариты (X × Y × Z)** | `109.5 × 80.0 × 95.0 мм` |
| **Детали (2)** | `None`, `None` |
| **Вершины / Треугольники** | `376` / `744` |

Сборка `.3mf` локально: `uv run python scripts/build_assets.py --low-poly`

## Сравнение рендера (одинаковая камера и палитра)

| Blender 5.3 (Cycles CPU) | `modelator_render` (Rust CPU, SSAA 4×4) |
| :---: | :---: |
| <img src="preview_blender.png" width="360" alt="coffee_mug — Blender 5.3 Cycles"><br><sub>Blender 5.3 Cycles (3-точечный студийный свет)</sub> | <img src="preview_modelator.png" width="360" alt="coffee_mug — modelator_render"><br><sub>`modelator_render` (Rust CPU, SSAA 4×4)</sub> |

## Чертёж 2×2 с координатной сеткой (`render_blueprint`)

<img src="preview_blueprint.png" width="740" alt="coffee_mug — Blueprint 2x2">
