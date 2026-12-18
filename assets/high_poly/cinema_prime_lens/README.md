# Мануальный кинообъектив (Cinema Prime Lens)

> **High-Poly · Кинооптика** · [Скрипт генерации](../../../experiments/hard_surface_trio/cinema_prime_lens/build_model.py) · [Раздел `high_poly`](../README.md) · [Каталог всех ассетов](../../README.md)

Компактный кинообъектив с 3-лепестковым байонетом, двумя зубчатыми кольцами follow-focus (модуль 0.8), рычагом фокусировки, 4-лепестковой блендой, концентрическими светозащитными рёбрами и выпуклой передней линзой.

| Параметр | Значение |
| :--- | :--- |
| **Габариты (X × Y × Z)** | `98.0 × 85.2 × 81.3 мм` |
| **Детали (6)** | `Bayonet mount`, `Main lens barrel`, `Aperture gear ring`, `Focus gear ring`, `Petal lens hood`, `Front optical element` |
| **Вершины / Треугольники** | `159 314` / `318 624` |

Сборка `.3mf` локально: `uv run python scripts/build_assets.py --high-poly`

## Сравнение рендера (одинаковая камера и палитра)

| Blender 5.3 (Cycles CPU) | `modelator_render` (Rust CPU, SSAA 4×4) |
| :---: | :---: |
| <img src="preview_blender.png" width="360" alt="cinema_prime_lens — Blender 5.3 Cycles"><br><sub>Blender 5.3 Cycles (3-точечный студийный свет)</sub> | <img src="preview_modelator.png" width="360" alt="cinema_prime_lens — modelator_render"><br><sub>`modelator_render` (Rust CPU, SSAA 4×4)</sub> |

## Чертёж 2×2 с координатной сеткой (`render_blueprint`)

<img src="preview_blueprint.png" width="740" alt="cinema_prime_lens — Blueprint 2x2">
