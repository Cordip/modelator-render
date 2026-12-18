# Шестиколёсный планетоход (Planetary Exploration Rover)

> **High-Poly · Космонавтика / робототехника** · [Скрипт генерации](../../../experiments/hard_surface_trio/planetary_rover/build_model.py) · [Раздел `high_poly`](../README.md) · [Каталог всех ассетов](../../README.md)

Гранёный приборный корпус с утопленными радиаторными решётками и термопанелями, подвеска rocker-bogie с верхним дифференциалом, 6 спицевых колёс с шевронным протектором, мачта со стереокамерой и параболическая антенна.

| Параметр | Значение |
| :--- | :--- |
| **Габариты (X × Y × Z)** | `356.0 × 246.0 × 229.0 мм` |
| **Детали (6)** | `Main chassis`, `Trim and thermal panels`, `Rocker-bogie suspension`, `Grouser wheels`, `Camera mast`, `High-gain dish antenna` |
| **Вершины / Треугольники** | `147 815` / `294 898` |

Сборка `.3mf` локально: `uv run python scripts/build_assets.py --high-poly`

## Сравнение рендера (одинаковая камера и палитра)

| Blender 5.3 (Cycles CPU) | `modelator_render` (Rust CPU, SSAA 4×4) |
| :---: | :---: |
| <img src="preview_blender.png" width="360" alt="planetary_rover — Blender 5.3 Cycles"><br><sub>Blender 5.3 Cycles (3-точечный студийный свет)</sub> | <img src="preview_modelator.png" width="360" alt="planetary_rover — modelator_render"><br><sub>`modelator_render` (Rust CPU, SSAA 4×4)</sub> |

## Чертёж 2×2 с координатной сеткой (`render_blueprint`)

<img src="preview_blueprint.png" width="740" alt="planetary_rover — Blueprint 2x2">
