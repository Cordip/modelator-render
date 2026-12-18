# Примеры High-Poly моделей (сделаны в Blender)

> **Важно:** все `high_poly`-модели в этой папке созданы с помощью **Blender (`bpy`)** (hard-surface + Subdivision Surface + bevel/creases). Для запуска самих скриптов генерации требуется установленный Blender 4.2+ / 5.x, однако сам рендерер `modelator-render` работает полностью без Blender.

В каждой подпапке лежат только исходный скрипт сборки (`build_model.py`) и исходный визуальный референс (`reference.jpg`). Готовые превью (сравнение Blender Cycles vs `modelator_render` и чертежи 2×2) хранятся в [`assets/high_poly/`](../../assets/high_poly/README.md).

| Модель | Скрипт Blender | Референс | Детали / полигоны | Превью |
| :--- | :--- | :--- | :--- | :--- |
| **`c_clamp`** (чугунная струбцина) | [`c_clamp/build_model.py`](c_clamp/build_model.py) | [`reference.jpg`](c_clamp/reference.jpg) | 5 деталей · 247 364 tris | [`assets/high_poly/c_clamp/`](../../assets/high_poly/c_clamp/) |
| **`cinema_prime_lens`** (кинообъектив) | [`cinema_prime_lens/build_model.py`](cinema_prime_lens/build_model.py) | [`reference.jpg`](cinema_prime_lens/reference.jpg) | 6 деталей · 318 624 tris | [`assets/high_poly/cinema_prime_lens/`](../../assets/high_poly/cinema_prime_lens/) |
| **`flanged_gate_valve`** (фланцевая задвижка) | [`flanged_gate_valve/build_model.py`](flanged_gate_valve/build_model.py) | [`reference.jpg`](flanged_gate_valve/reference.jpg) | 6 деталей · 321 022 tris | [`assets/high_poly/flanged_gate_valve/`](../../assets/high_poly/flanged_gate_valve/) |
| **`planetary_rover`** (6-колёсный планетоход) | [`planetary_rover/build_model.py`](planetary_rover/build_model.py) | [`reference.jpg`](planetary_rover/reference.jpg) | 6 деталей · 294 898 tris | [`assets/high_poly/planetary_rover/`](../../assets/high_poly/planetary_rover/) |
| **`space_trooper`** (космодесантник) | [`space_trooper/build_model.py`](space_trooper/build_model.py) | [`reference.jpg`](space_trooper/reference.jpg) | 6 деталей · 324 018 tris | [`assets/high_poly/space_trooper/`](../../assets/high_poly/space_trooper/) |
| **`siege_dreadnought`** (осадный дредноут) | [`siege_dreadnought/build_model.py`](siege_dreadnought/build_model.py) | [`reference.jpg`](siege_dreadnought/reference.jpg) | 7 деталей · 321k / **19.73M Ultra** | [`assets/high_poly/siege_dreadnought/`](../../assets/high_poly/siege_dreadnought/) |

## Локальная сборка `.3mf` через Blender

```bash
# Собрать все high-poly .3mf модели:
uv run python scripts/build_assets.py --high-poly

# Или собрать одну конкретную модель:
uv run python scripts/build_assets.py --only cinema_prime_lens

# Ultra-вариант дредноута на ~20M треугольников (для стресс-тестов):
blender --background --factory-startup --python examples/high_poly/siege_dreadnought/build_model.py -- --ultra
```
