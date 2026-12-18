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
| **[c_clamp](high_poly/c_clamp/)**<br>Струбцина · [скрипт](../experiments/pilot_c_clamp/blender_bpy_v2/build_clamp.py)<br>`101.6 × 23.4 × 149.9 мм`<br>5 деталей · 247 364 tris | <img src="high_poly/c_clamp/preview_blender.png" width="220" alt="c_clamp Blender"><br><sub>Blender 5.3 Cycles</sub> | <img src="high_poly/c_clamp/preview_modelator.png" width="220" alt="c_clamp modelator_render"><br><sub>modelator_render (SSAA 4×4 + Cavity)</sub> | <img src="high_poly/c_clamp/preview_blueprint.png" width="220" alt="c_clamp blueprint"><br><sub>Blueprint 2×2 + сетка</sub> |
| **[cinema_prime_lens](high_poly/cinema_prime_lens/)**<br>Кинообъектив · [скрипт](../experiments/hard_surface_trio/cinema_prime_lens/build_model.py)<br>`98.0 × 85.2 × 81.3 мм`<br>6 деталей · 318 624 tris | <img src="high_poly/cinema_prime_lens/preview_blender.png" width="220" alt="cinema_prime_lens Blender"><br><sub>Blender 5.3 Cycles</sub> | <img src="high_poly/cinema_prime_lens/preview_modelator.png" width="220" alt="cinema_prime_lens modelator_render"><br><sub>modelator_render (SSAA 4×4 + Cavity)</sub> | <img src="high_poly/cinema_prime_lens/preview_blueprint.png" width="220" alt="cinema_prime_lens blueprint"><br><sub>Blueprint 2×2 + сетка</sub> |
| **[flanged_gate_valve](high_poly/flanged_gate_valve/)**<br>Фланцевая задвижка · [скрипт](../experiments/hard_surface_trio/flanged_gate_valve/build_model.py)<br>`220.0 × 149.9 × 260.0 мм`<br>6 деталей · 321 022 tris | <img src="high_poly/flanged_gate_valve/preview_blender.png" width="220" alt="flanged_gate_valve Blender"><br><sub>Blender 5.3 Cycles</sub> | <img src="high_poly/flanged_gate_valve/preview_modelator.png" width="220" alt="flanged_gate_valve modelator_render"><br><sub>modelator_render (SSAA 4×4 + Cavity)</sub> | <img src="high_poly/flanged_gate_valve/preview_blueprint.png" width="220" alt="flanged_gate_valve blueprint"><br><sub>Blueprint 2×2 + сетка</sub> |
| **[planetary_rover](high_poly/planetary_rover/)**<br>6-колёсный планетоход · [скрипт](../experiments/hard_surface_trio/planetary_rover/build_model.py)<br>`356.0 × 246.0 × 229.0 мм`<br>6 деталей · 294 898 tris | <img src="high_poly/planetary_rover/preview_blender.png" width="220" alt="planetary_rover Blender"><br><sub>Blender 5.3 Cycles</sub> | <img src="high_poly/planetary_rover/preview_modelator.png" width="220" alt="planetary_rover modelator_render"><br><sub>modelator_render (SSAA 4×4 + Cavity)</sub> | <img src="high_poly/planetary_rover/preview_blueprint.png" width="220" alt="planetary_rover blueprint"><br><sub>Blueprint 2×2 + сетка</sub> |

---

## [Low-Poly](low_poly/) (процедурные тестовые модели, 192–1 024 треугольника)

| Модель | Blender 5.3 (Cycles CPU) | `modelator_render` (Rust CPU) | Чертёж 2×2 с CAD-сеткой |
| :--- | :---: | :---: | :---: |
| **[coffee_mug](low_poly/coffee_mug/)**<br>Кружка с ручкой<br>`106.0 × 80.0 × 95.0 мм`<br>2 детали · 744 tris | <img src="low_poly/coffee_mug/preview_blender.png" width="220" alt="coffee_mug Blender"><br><sub>Blender 5.3 Cycles</sub> | <img src="low_poly/coffee_mug/preview_modelator.png" width="220" alt="coffee_mug modelator_render"><br><sub>modelator_render (SSAA 4×4 + Cavity)</sub> | <img src="low_poly/coffee_mug/preview_blueprint.png" width="220" alt="coffee_mug blueprint"><br><sub>Blueprint 2×2 + сетка</sub> |
| **[l_bracket](low_poly/l_bracket/)**<br>Уголок с ребром жёсткости<br>`100.0 × 60.0 × 80.0 мм`<br>5 деталей · 192 tris | <img src="low_poly/l_bracket/preview_blender.png" width="220" alt="l_bracket Blender"><br><sub>Blender 5.3 Cycles</sub> | <img src="low_poly/l_bracket/preview_modelator.png" width="220" alt="l_bracket modelator_render"><br><sub>modelator_render (SSAA 4×4 + Cavity)</sub> | <img src="low_poly/l_bracket/preview_blueprint.png" width="220" alt="l_bracket blueprint"><br><sub>Blueprint 2×2 + сетка</sub> |
| **[shovel](low_poly/shovel/)**<br>Лопата из ТЗ (базовая)<br>`124.0 × 22.0 × 354.0 мм`<br>4 детали · 316 tris | <img src="low_poly/shovel/preview_blender.png" width="220" alt="shovel Blender"><br><sub>Blender 5.3 Cycles</sub> | <img src="low_poly/shovel/preview_modelator.png" width="220" alt="shovel modelator_render"><br><sub>modelator_render (SSAA 4×4 + Cavity)</sub> | <img src="low_poly/shovel/preview_blueprint.png" width="220" alt="shovel blueprint"><br><sub>Blueprint 2×2 + сетка</sub> |
| **[shovel_short](low_poly/shovel_short/)**<br>Лопата (черенок укорочен на 1/3)<br>`124.0 × 22.0 × 274.0 мм`<br>4 детали · 316 tris | <img src="low_poly/shovel_short/preview_blender.png" width="220" alt="shovel_short Blender"><br><sub>Blender 5.3 Cycles</sub> | <img src="low_poly/shovel_short/preview_modelator.png" width="220" alt="shovel_short modelator_render"><br><sub>modelator_render (SSAA 4×4 + Cavity)</sub> | <img src="low_poly/shovel_short/preview_blueprint.png" width="220" alt="shovel_short blueprint"><br><sub>Blueprint 2×2 + сетка</sub> |
| **[spur_gear](low_poly/spur_gear/)**<br>Цилиндрическая шестерня<br>`76.0 × 76.0 × 16.0 мм`<br>2 детали · 1 024 tris | <img src="low_poly/spur_gear/preview_blender.png" width="220" alt="spur_gear Blender"><br><sub>Blender 5.3 Cycles</sub> | <img src="low_poly/spur_gear/preview_modelator.png" width="220" alt="spur_gear modelator_render"><br><sub>modelator_render (SSAA 4×4 + Cavity)</sub> | <img src="low_poly/spur_gear/preview_blueprint.png" width="220" alt="spur_gear blueprint"><br><sub>Blueprint 2×2 + сетка</sub> |
