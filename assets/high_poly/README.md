# High-Poly ассеты (`assets/high_poly/`)

Сложные многодетальные SubD hard-surface модели (247k–321k треугольников) из разных отраслей и масштабов, построенные в Blender 5.3 без сырых `BOOLEAN UNION`. [Назад в общий каталог](../README.md).

Собрать `.3mf`-файлы локально (требуется Blender 5.x):
```bash
uv run python scripts/build_assets.py --high-poly
```

| Модель | Blender 5.3 (Cycles CPU) | `modelator_render` (Rust CPU) | Чертёж 2×2 с CAD-сеткой |
| :--- | :---: | :---: | :---: |
| **[c_clamp](c_clamp/)** ([скрипт](../../experiments/pilot_c_clamp/blender_bpy_v2/build_clamp.py))<br>Чугунная струбцина · инструмент<br>`101.6 × 23.4 × 149.9 мм`<br>5 деталей · 247 364 tris | <img src="c_clamp/preview_blender.png" width="220" alt="c_clamp Blender"><br><sub>Blender 5.3 Cycles</sub> | <img src="c_clamp/preview_modelator.png" width="220" alt="c_clamp modelator_render"><br><sub>modelator_render (SSAA 4×4 + Cavity)</sub> | <img src="c_clamp/preview_blueprint.png" width="220" alt="c_clamp blueprint"><br><sub>Blueprint 2×2 + сетка</sub> |
| **[cinema_prime_lens](cinema_prime_lens/)** ([скрипт](../../experiments/hard_surface_trio/cinema_prime_lens/build_model.py))<br>Кинообъектив · кинооптика<br>`98.0 × 85.2 × 81.3 мм`<br>6 деталей · 318 624 tris | <img src="cinema_prime_lens/preview_blender.png" width="220" alt="cinema_prime_lens Blender"><br><sub>Blender 5.3 Cycles</sub> | <img src="cinema_prime_lens/preview_modelator.png" width="220" alt="cinema_prime_lens modelator_render"><br><sub>modelator_render (SSAA 4×4 + Cavity)</sub> | <img src="cinema_prime_lens/preview_blueprint.png" width="220" alt="cinema_prime_lens blueprint"><br><sub>Blueprint 2×2 + сетка</sub> |
| **[flanged_gate_valve](flanged_gate_valve/)** ([скрипт](../../experiments/hard_surface_trio/flanged_gate_valve/build_model.py))<br>Фланцевая задвижка · энергетика<br>`220.0 × 149.9 × 260.0 мм`<br>6 деталей · 321 022 tris | <img src="flanged_gate_valve/preview_blender.png" width="220" alt="flanged_gate_valve Blender"><br><sub>Blender 5.3 Cycles</sub> | <img src="flanged_gate_valve/preview_modelator.png" width="220" alt="flanged_gate_valve modelator_render"><br><sub>modelator_render (SSAA 4×4 + Cavity)</sub> | <img src="flanged_gate_valve/preview_blueprint.png" width="220" alt="flanged_gate_valve blueprint"><br><sub>Blueprint 2×2 + сетка</sub> |
| **[planetary_rover](planetary_rover/)** ([скрипт](../../experiments/hard_surface_trio/planetary_rover/build_model.py))<br>6-колёсный планетоход · космос<br>`356.0 × 246.0 × 229.0 мм`<br>6 деталей · 294 898 tris | <img src="planetary_rover/preview_blender.png" width="220" alt="planetary_rover Blender"><br><sub>Blender 5.3 Cycles</sub> | <img src="planetary_rover/preview_modelator.png" width="220" alt="planetary_rover modelator_render"><br><sub>modelator_render (SSAA 4×4 + Cavity)</sub> | <img src="planetary_rover/preview_blueprint.png" width="220" alt="planetary_rover blueprint"><br><sub>Blueprint 2×2 + сетка</sub> |
