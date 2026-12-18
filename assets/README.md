# Каталог 3D-ассетов (`assets/`)

Бинарные `.3mf`-файлы **не хранятся в Git** (`*.3mf` в `.gitignore`), чтобы не раздувать репозиторий — все модели воспроизводимо собираются локально одной командой:

```bash
uv run python scripts/build_assets.py          # собрать low_poly (без Blender, < 1 с)
uv run python scripts/build_assets.py --all    # собрать low_poly + high_poly (нужен Blender 5.x)
```

В каждой папке ассета в репозитории хранятся готовые превью и `README.md`:
- `preview_blender.png` — эталонный студийный рендер в **Blender 5.3 (Cycles CPU, 3-точечный свет)**;
- `preview_modelator.png` — рендер в **`modelator_render` (Rust CPU, SSAA 4×4 + CAD Cavity)** с абсолютно идентичной камеры и палитры;
- `preview_blueprint.png` — сводный чертёж 2×2 (`FRONT | RIGHT / TOP | ISO`) с координатной сеткой в мм.

---

## [High-Poly](high_poly/) (сложные SubD hard-surface модели, 240k–320k треугольников)

| Модель | Blender 5.3 (Cycles CPU) | `modelator_render` (Rust CPU) | Чертёж 2×2 с CAD-сеткой |
| :--- | :---: | :---: | :---: |
| **[c_clamp](high_poly/c_clamp/)**<br>Струбцина · [скрипт](../experiments/pilot_c_clamp/blender_bpy_v2/build_clamp.py)<br>`101.6 × 23.4 × 149.9 мм`<br>5 деталей · 247 364 tris | <img src="high_poly/c_clamp/preview_blender.png" width="220" alt="c_clamp Blender"> | <img src="high_poly/c_clamp/preview_modelator.png" width="220" alt="c_clamp modelator_render"> | <img src="high_poly/c_clamp/preview_blueprint.png" width="220" alt="c_clamp blueprint"> |
| **[cinema_prime_lens](high_poly/cinema_prime_lens/)**<br>Кинообъектив · [скрипт](../experiments/hard_surface_trio/cinema_prime_lens/build_model.py)<br>`98.0 × 85.2 × 81.3 мм`<br>6 деталей · 318 624 tris | <img src="high_poly/cinema_prime_lens/preview_blender.png" width="220" alt="cinema_prime_lens Blender"> | <img src="high_poly/cinema_prime_lens/preview_modelator.png" width="220" alt="cinema_prime_lens modelator_render"> | <img src="high_poly/cinema_prime_lens/preview_blueprint.png" width="220" alt="cinema_prime_lens blueprint"> |
| **[flanged_gate_valve](high_poly/flanged_gate_valve/)**<br>Фланцевая задвижка · [скрипт](../experiments/hard_surface_trio/flanged_gate_valve/build_model.py)<br>`220.0 × 149.9 × 260.0 мм`<br>6 деталей · 321 022 tris | <img src="high_poly/flanged_gate_valve/preview_blender.png" width="220" alt="flanged_gate_valve Blender"> | <img src="high_poly/flanged_gate_valve/preview_modelator.png" width="220" alt="flanged_gate_valve modelator_render"> | <img src="high_poly/flanged_gate_valve/preview_blueprint.png" width="220" alt="flanged_gate_valve blueprint"> |
| **[planetary_rover](high_poly/planetary_rover/)**<br>6-колёсный планетоход · [скрипт](../experiments/hard_surface_trio/planetary_rover/build_model.py)<br>`356.0 × 246.0 × 229.0 мм`<br>6 деталей · 294 898 tris | <img src="high_poly/planetary_rover/preview_blender.png" width="220" alt="planetary_rover Blender"> | <img src="high_poly/planetary_rover/preview_modelator.png" width="220" alt="planetary_rover modelator_render"> | <img src="high_poly/planetary_rover/preview_blueprint.png" width="220" alt="planetary_rover blueprint"> |
| **[space_trooper](high_poly/space_trooper/)**<br>Космодесантник · [скрипт](../experiments/miniatures/space_trooper/build_model.py)<br>`73.1 × 72.0 × 110.0 мм`<br>6 деталей · 324 018 tris | <img src="high_poly/space_trooper/preview_blender.png" width="220" alt="space_trooper Blender"> | <img src="high_poly/space_trooper/preview_modelator.png" width="220" alt="space_trooper modelator_render"> | <img src="high_poly/space_trooper/preview_blueprint.png" width="220" alt="space_trooper blueprint"> |
| **[siege_dreadnought](high_poly/siege_dreadnought/)**<br>Осадный дредноут (+20M Ultra) · [скрипт](../experiments/miniatures/siege_dreadnought/build_model.py)<br>`138.0 × 118.0 × 145.0 мм`<br>7 деталей · 321k / **19.73M tris** | <img src="high_poly/siege_dreadnought/preview_blender.png" width="220" alt="siege_dreadnought Blender"> | <img src="high_poly/siege_dreadnought/preview_modelator.png" width="220" alt="siege_dreadnought modelator_render"> | <img src="high_poly/siege_dreadnought/preview_blueprint.png" width="220" alt="siege_dreadnought blueprint"> |

---

## [Low-Poly](low_poly/) (процедурные тестовые модели, 192–1 024 треугольника)

| Модель | Blender 5.3 (Cycles CPU) | `modelator_render` (Rust CPU) | Чертёж 2×2 с CAD-сеткой |
| :--- | :---: | :---: | :---: |
| **[coffee_mug](low_poly/coffee_mug/)**<br>Кружка с ручкой<br>`109.5 × 80.0 × 95.0 мм`<br>2 детали · 744 tris | <img src="low_poly/coffee_mug/preview_blender.png" width="220" alt="coffee_mug Blender"> | <img src="low_poly/coffee_mug/preview_modelator.png" width="220" alt="coffee_mug modelator_render"> | <img src="low_poly/coffee_mug/preview_blueprint.png" width="220" alt="coffee_mug blueprint"> |
| **[l_bracket](low_poly/l_bracket/)**<br>Уголок с ребром жёсткости<br>`90.0 × 70.0 × 85.0 мм`<br>5 деталей · 192 tris | <img src="low_poly/l_bracket/preview_blender.png" width="220" alt="l_bracket Blender"> | <img src="low_poly/l_bracket/preview_modelator.png" width="220" alt="l_bracket modelator_render"> | <img src="low_poly/l_bracket/preview_blueprint.png" width="220" alt="l_bracket blueprint"> |
| **[shovel](low_poly/shovel/)**<br>Лопата из ТЗ (базовая)<br>`124.0 × 22.0 × 354.0 мм`<br>4 детали · 316 tris | <img src="low_poly/shovel/preview_blender.png" width="220" alt="shovel Blender"> | <img src="low_poly/shovel/preview_modelator.png" width="220" alt="shovel modelator_render"> | <img src="low_poly/shovel/preview_blueprint.png" width="220" alt="shovel blueprint"> |
| **[shovel_short](low_poly/shovel_short/)**<br>Лопата (черенок укорочен на 1/3)<br>`124.0 × 22.0 × 274.0 мм`<br>4 детали · 316 tris | <img src="low_poly/shovel_short/preview_blender.png" width="220" alt="shovel_short Blender"> | <img src="low_poly/shovel_short/preview_modelator.png" width="220" alt="shovel_short modelator_render"> | <img src="low_poly/shovel_short/preview_blueprint.png" width="220" alt="shovel_short blueprint"> |
| **[spur_gear](low_poly/spur_gear/)**<br>Цилиндрическая шестерня<br>`95.8 × 95.8 × 20.0 мм`<br>2 детали · 1 024 tris | <img src="low_poly/spur_gear/preview_blender.png" width="220" alt="spur_gear Blender"> | <img src="low_poly/spur_gear/preview_modelator.png" width="220" alt="spur_gear modelator_render"> | <img src="low_poly/spur_gear/preview_blueprint.png" width="220" alt="spur_gear blueprint"> |
