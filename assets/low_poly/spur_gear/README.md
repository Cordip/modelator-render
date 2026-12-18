# Цилиндрическая шестерня (Spur Gear)

> **Low-Poly · Машиностроение** · [Скрипт генерации](../../../packages/modelator-render/python/modelator_render/models.py) · [Раздел `low_poly`](../README.md) · [Каталог всех ассетов](../../README.md)

Зубчатое колесо с запрессованной кольцевой ступицей (исправленная модель без Z-fighting).

| Параметр | Значение |
| :--- | :--- |
| **Габариты (X × Y × Z)** | `95.8 × 95.8 × 20.0 мм` |
| **Детали (2)** | `None`, `None` |
| **Вершины / Треугольники** | `512` / `1 024` |

Сборка `.3mf` локально: `uv run python scripts/build_assets.py --low-poly`

## Сравнение рендера (одинаковая камера и палитра)

| Blender 5.3 (Cycles CPU) | `modelator_render` (Rust CPU, SSAA 4×4) |
| :---: | :---: |
| <img src="preview_blender.png" width="360" alt="spur_gear — Blender 5.3 Cycles"><br><sub>Blender 5.3 Cycles (3-точечный студийный свет)</sub> | <img src="preview_modelator.png" width="360" alt="spur_gear — modelator_render"><br><sub>`modelator_render` (Rust CPU, SSAA 4×4)</sub> |

## Чертёж 2×2 с координатной сеткой (`render_blueprint`)

<img src="preview_blueprint.png" width="740" alt="spur_gear — Blueprint 2x2">
