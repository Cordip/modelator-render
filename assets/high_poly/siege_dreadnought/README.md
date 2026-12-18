# Тяжёлый осадный дредноут-шагоход (Heavy Siege Assault Dreadnought)

> **High-Poly + Ultra 20M · Настольная миниатюра (100% hard-surface, без лица)** · [Скрипт генерации](../../../experiments/miniatures/siege_dreadnought/build_model.py) · [Раздел `high_poly`](../README.md) · [Каталог всех ассетов](../../README.md)

Тяжёлый штурмовой шагоход-дредноут на круглой тактической подставке: бронированный саркофаг с утопленным шлемом-сенсором, спаренные нагрудные спонсоны, 6-ствольная роторная автопушка с перфорированным кожухом, барабанным магазином и лентой из отдельных патронов, 3-палая гидравлическая клешня с огнемётом, двухтурбинный реактор со шлангами, ноги с гидропоршнями и база с рифлением «чечевица», перфорированной решёткой, трубой и гильзами.

| Параметр | Standard (`.3mf`) | Ultra (`--ultra`, ~20M) |
| :--- | :---: | :---: |
| **Габариты (X × Y × Z)** | `138.0 × 118.0 × 145.0 мм` | `138.0 × 118.0 × 145.0 мм` |
| **Детали** | 7 (`Sarcophagus torso`, `Helmeted sensor head`, `Rotary autocannon`, `Siege power claw`, `Reactor power pack`, `Armored walker legs`, `Industrial tactical base`) | 7 (микродетализация под 12K SLA) |
| **Вершины / Треугольники** | `160 075` / `321 230` | `9 862 105` / **`19 725 290`** |
| **Память сцены в `modelator_render`** | `5.78 МБ` | **`355.05 МБ`** |
| **Загрузка / рендер 800×800 в `modelator_render`** | `< 0.2 с` | `2.04 с` / **`9.23 с` (CPU)** |

Сборка локально:
- Standard `.3mf`: `uv run python scripts/build_assets.py --high-poly`
- Ultra ~20M: `blender --background --factory-startup --python experiments/miniatures/siege_dreadnought/build_model.py -- --ultra`

## Сравнение рендера Standard (одинаковая камера и палитра)

| Blender 5.3 (Cycles CPU) | `modelator_render` (Rust CPU, SSAA 4×4 + Cavity) |
| :---: | :---: |
| <img src="preview_blender.png" width="360" alt="siege_dreadnought — Blender 5.3 Cycles"><br><sub>Blender 5.3 Cycles (3-точечный студийный свет)</sub> | <img src="preview_modelator.png" width="360" alt="siege_dreadnought — modelator_render"><br><sub>`modelator_render` (Rust CPU, SSAA 4×4 + CAD Cavity)</sub> |

## Режим Ultra — 19 725 290 треугольников в `modelator_render` (CPU, 355 МБ RAM)

| Общий вид (19.73M tris, 9.2 с на CPU) | Крупный план минигана, ленты и шестигранных болтов |
| :---: | :---: |
| <img src="preview_20m_iso.png" width="360" alt="siege_dreadnought 20M ISO"> | <img src="preview_20m_closeup.png" width="360" alt="siege_dreadnought 20M closeup"> |

## Чертёж 2×2 с координатной сеткой (`render_blueprint`)

<img src="preview_blueprint.png" width="740" alt="siege_dreadnought — Blueprint 2x2">
