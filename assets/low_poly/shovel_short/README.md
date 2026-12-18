# Лопата из ТЗ — укороченный черенок (Shovel Short)

> **Low-Poly · Базовый пример ТЗ** · [Скрипт генерации](../../../packages/modelator-render/python/modelator_render/models.py) · [Раздел `low_poly`](../README.md) · [Каталог всех ассетов](../../README.md)

Вариант базовой лопаты с черенком, укороченным на треть (для демонстрации редактирования по ТЗ).

| Параметр | Значение |
| :--- | :--- |
| **Габариты (X × Y × Z)** | `124.0 × 22.0 × 274.0 мм` |
| **Детали (4)** | `None`, `None`, `None`, `None` |
| **Вершины / Треугольники** | `166` / `316` |

Сборка `.3mf` локально: `uv run python scripts/build_assets.py --low-poly`

## Сравнение рендера (одинаковая камера и палитра)

| Blender 5.3 (Cycles CPU) | `modelator_render` (Rust CPU, SSAA 4×4) |
| :---: | :---: |
| <img src="preview_blender.png" width="360" alt="shovel_short — Blender 5.3 Cycles"><br><sub>Blender 5.3 Cycles (3-точечный студийный свет)</sub> | <img src="preview_modelator.png" width="360" alt="shovel_short — modelator_render"><br><sub>`modelator_render` (Rust CPU, SSAA 4×4)</sub> |

## Чертёж 2×2 с координатной сеткой (`render_blueprint`)

<img src="preview_blueprint.png" width="740" alt="shovel_short — Blueprint 2x2">
