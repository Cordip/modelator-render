# Low-Poly ассеты (`assets/low_poly/`)

Компактные процедурные модели (192–1 024 треугольника) для быстрых примеров, отладки стыков и автоматических тестов. [Назад в общий каталог](../README.md).

Собрать `.3mf`-файлы локально (чистый Python, без Blender):
```bash
uv run python scripts/build_assets.py --low-poly
```

| Модель | Blender 5.3 (Cycles CPU) | `modelator_render` (Rust CPU) | Чертёж 2×2 с CAD-сеткой |
| :--- | :---: | :---: | :---: |
| **[coffee_mug](coffee_mug/)**<br>Кружка с ручкой<br>`109.5 × 80.0 × 95.0 мм`<br>2 детали · 744 tris | <img src="coffee_mug/preview_blender.png" width="220" alt="coffee_mug Blender"> | <img src="coffee_mug/preview_modelator.png" width="220" alt="coffee_mug modelator_render"> | <img src="coffee_mug/preview_blueprint.png" width="220" alt="coffee_mug blueprint"> |
| **[l_bracket](l_bracket/)**<br>Уголок с ребром жёсткости<br>`90.0 × 70.0 × 85.0 мм`<br>5 деталей · 192 tris | <img src="l_bracket/preview_blender.png" width="220" alt="l_bracket Blender"> | <img src="l_bracket/preview_modelator.png" width="220" alt="l_bracket modelator_render"> | <img src="l_bracket/preview_blueprint.png" width="220" alt="l_bracket blueprint"> |
| **[shovel](shovel/)**<br>Лопата из ТЗ (базовая)<br>`124.0 × 22.0 × 354.0 мм`<br>4 детали · 316 tris | <img src="shovel/preview_blender.png" width="220" alt="shovel Blender"> | <img src="shovel/preview_modelator.png" width="220" alt="shovel modelator_render"> | <img src="shovel/preview_blueprint.png" width="220" alt="shovel blueprint"> |
| **[shovel_short](shovel_short/)**<br>Лопата (черенок укорочен на 1/3)<br>`124.0 × 22.0 × 274.0 мм`<br>4 детали · 316 tris | <img src="shovel_short/preview_blender.png" width="220" alt="shovel_short Blender"> | <img src="shovel_short/preview_modelator.png" width="220" alt="shovel_short modelator_render"> | <img src="shovel_short/preview_blueprint.png" width="220" alt="shovel_short blueprint"> |
| **[spur_gear](spur_gear/)**<br>Цилиндрическая шестерня<br>`95.8 × 95.8 × 20.0 мм`<br>2 детали · 1 024 tris | <img src="spur_gear/preview_blender.png" width="220" alt="spur_gear Blender"> | <img src="spur_gear/preview_modelator.png" width="220" alt="spur_gear modelator_render"> | <img src="spur_gear/preview_blueprint.png" width="220" alt="spur_gear blueprint"> |
