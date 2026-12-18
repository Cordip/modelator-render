# Тяжёлый космодесантник-штурмовик (Heavy Armored Space Trooper)

> **High-Poly · Настольная миниатюра (100% hard-surface, без лица)** · [Скрипт генерации](../../../experiments/miniatures/space_trooper/build_model.py) · [Раздел `high_poly`](../README.md) · [Каталог всех ассетов](../../README.md)

Коллекционная hard-surface миниатюра в силовой броне на тактической индустриальной базе: закрытый угловатый шлем с визором и респиратором, массивные наплечники с кантом и винтами со шлицами, гофрированные суставы, двухсопловый ранец-реактор, тяжёлая штурмовая винтовка с планкой Пикатинни, оптикой и вентилируемым кожухом, круглая база с решёткой, рифлением и трубами.

| Параметр | Значение |
| :--- | :--- |
| **Габариты (X × Y × Z)** | `73.1 × 72.0 × 110.0 мм` (база Ø 72 мм) |
| **Детали (6)** | `Armor plates`, `Pauldrons and trim`, `Undersuit and joints`, `Backpack power unit`, `Heavy assault rifle`, `Industrial tactical base` |
| **Треугольники** | `324 018` (`0` non-manifold, `0` Z-fighting, `5/5` culling match) |

Сборка `.3mf` локально: `uv run python scripts/build_assets.py --high-poly`

## Сравнение рендера (одинаковая камера и палитра)

| Blender 5.3 (Cycles CPU) | `modelator_render` (Rust CPU, SSAA 4×4 + Cavity) |
| :---: | :---: |
| <img src="preview_blender.png" width="360" alt="space_trooper — Blender 5.3 Cycles"><br><sub>Blender 5.3 Cycles (3-точечный студийный свет)</sub> | <img src="preview_modelator.png" width="360" alt="space_trooper — modelator_render"><br><sub>`modelator_render` (Rust CPU, SSAA 4×4 + CAD Cavity)</sub> |

## Чертёж 2×2 с координатной сеткой (`render_blueprint`)

<img src="preview_blueprint.png" width="740" alt="space_trooper — Blueprint 2x2">
