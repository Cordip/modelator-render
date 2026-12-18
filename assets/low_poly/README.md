# Low-Poly ассеты (`assets/low_poly/`)

Компактные процедурные модели (192–1 024 треугольника) для быстрых примеров, отладки стыков и автоматических тестов. [Назад в общий каталог](../README.md).

Собрать `.3mf`-файлы локально (чистый Python, без Blender):
```bash
uv run python scripts/build_assets.py --low-poly
```

| Модель | Blender 5.3 (Cycles CPU) | `modelator_render` (Rust CPU) | Чертёж 2×2 с CAD-сеткой |
| :--- | :---: | :---: | :---: |
| **[coffee_mug](coffee_mug/)**<br>Кружка с ручкой<br>`106.0 × 80.0 × 95.0 мм`<br>2 детали · 744 tris | <img src="coffee_mug/preview_blender.png" width="220" alt="coffee_mug Blender"><br><sub>Blender 5.3 Cycles</sub> | <img src="coffee_mug/preview_modelator.png" width="220" alt="coffee_mug modelator_render"><br><sub>modelator_render (SSAA 4×4 + Cavity)</sub> | <img src="coffee_mug/preview_blueprint.png" width="220" alt="coffee_mug blueprint"><br><sub>Blueprint 2×2 + сетка</sub> |
| **[l_bracket](l_bracket/)**<br>Уголок с ребром жёсткости<br>`100.0 × 60.0 × 80.0 мм`<br>5 деталей · 192 tris | <img src="l_bracket/preview_blender.png" width="220" alt="l_bracket Blender"><br><sub>Blender 5.3 Cycles</sub> | <img src="l_bracket/preview_modelator.png" width="220" alt="l_bracket modelator_render"><br><sub>modelator_render (SSAA 4×4 + Cavity)</sub> | <img src="l_bracket/preview_blueprint.png" width="220" alt="l_bracket blueprint"><br><sub>Blueprint 2×2 + сетка</sub> |
| **[shovel](shovel/)**<br>Лопата из ТЗ (базовая)<br>`124.0 × 22.0 × 354.0 мм`<br>4 детали · 316 tris | <img src="shovel/preview_blender.png" width="220" alt="shovel Blender"><br><sub>Blender 5.3 Cycles</sub> | <img src="shovel/preview_modelator.png" width="220" alt="shovel modelator_render"><br><sub>modelator_render (SSAA 4×4 + Cavity)</sub> | <img src="shovel/preview_blueprint.png" width="220" alt="shovel blueprint"><br><sub>Blueprint 2×2 + сетка</sub> |
| **[shovel_short](shovel_short/)**<br>Лопата (черенок укорочен на 1/3)<br>`124.0 × 22.0 × 274.0 мм`<br>4 детали · 316 tris | <img src="shovel_short/preview_blender.png" width="220" alt="shovel_short Blender"><br><sub>Blender 5.3 Cycles</sub> | <img src="shovel_short/preview_modelator.png" width="220" alt="shovel_short modelator_render"><br><sub>modelator_render (SSAA 4×4 + Cavity)</sub> | <img src="shovel_short/preview_blueprint.png" width="220" alt="shovel_short blueprint"><br><sub>Blueprint 2×2 + сетка</sub> |
| **[spur_gear](spur_gear/)**<br>Цилиндрическая шестерня<br>`76.0 × 76.0 × 16.0 мм`<br>2 детали · 1 024 tris | <img src="spur_gear/preview_blender.png" width="220" alt="spur_gear Blender"><br><sub>Blender 5.3 Cycles</sub> | <img src="spur_gear/preview_modelator.png" width="220" alt="spur_gear modelator_render"><br><sub>modelator_render (SSAA 4×4 + Cavity)</sub> | <img src="spur_gear/preview_blueprint.png" width="220" alt="spur_gear blueprint"><br><sub>Blueprint 2×2 + сетка</sub> |
