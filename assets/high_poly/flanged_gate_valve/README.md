# Промышленная фланцевая задвижка (Industrial Flanged Gate Valve)

> **High-Poly · Энергетика / гидравлика** · [Скрипт генерации](../../../experiments/hard_surface_trio/flanged_gate_valve/build_model.py) · [Раздел `high_poly`](../README.md) · [Каталог всех ассетов](../../README.md)

Три цельные SubD-отливки (шарообразный корпус, крышка с арочным бугелем и проушинами сальника, 5-спицевый штурвал), два 8-болтовых фланца, шпильки с шестигранными гайками и резьбовой шпиндель.

| Параметр | Значение |
| :--- | :--- |
| **Габариты (X × Y × Z)** | `220.0 × 149.9 × 260.0 мм` |
| **Детали (6)** | `Cast valve body`, `Pipe flanges`, `Bonnet and yoke`, `Packing gland and fasteners`, `Rising threaded stem`, `Spoked handwheel` |
| **Вершины / Треугольники** | `160 443` / `321 022` |

Сборка `.3mf` локально: `uv run python scripts/build_assets.py --high-poly`

## Сравнение рендера (одинаковая камера и палитра)

| Blender 5.3 (Cycles CPU) | `modelator_render` (Rust CPU, SSAA 4×4) |
| :---: | :---: |
| <img src="preview_blender.png" width="360" alt="flanged_gate_valve — Blender 5.3 Cycles"><br><sub>Blender 5.3 Cycles (3-точечный студийный свет)</sub> | <img src="preview_modelator.png" width="360" alt="flanged_gate_valve — modelator_render"><br><sub>`modelator_render` (Rust CPU, SSAA 4×4)</sub> |

## Чертёж 2×2 с координатной сеткой (`render_blueprint`)

<img src="preview_blueprint.png" width="740" alt="flanged_gate_valve — Blueprint 2x2">
