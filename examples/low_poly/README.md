# Примеры Low-Poly моделей (чистый Python, без Blender)

Все `low_poly`-модели генерируются процедурно встроенным модулем [`modelator_render.models`](../../packages/modelator-render/python/modelator_render/models.py) — внешние редакторы (Blender и др.) **не требуются**.

| Модель | Функция в `modelator_render.models` | Детали | Галерея превью |
| :--- | :--- | :--- | :--- |
| **`coffee_mug`** | `make_coffee_mug()` | Корпус + ручка | [`assets/low_poly/coffee_mug/`](../../assets/low_poly/coffee_mug/) |
| **`l_bracket`** | `make_l_bracket()` | Уголок, ребро жёсткости, бобышки | [`assets/low_poly/l_bracket/`](../../assets/low_poly/l_bracket/) |
| **`shovel`** | `make_shovel(handle_length=240.0)` | Полотно, тулейка, длинный черенок | [`assets/low_poly/shovel/`](../../assets/low_poly/shovel/) |
| **`shovel_short`** | `make_shovel(handle_length=160.0)` | Укороченный черенок (сценарий правки из ТЗ) | [`assets/low_poly/shovel_short/`](../../assets/low_poly/shovel_short/) |
| **`spur_gear`** | `make_gear(coplanar_bore=False)` | Зубчатое колесо + бронзовая втулка | [`assets/low_poly/spur_gear/`](../../assets/low_poly/spur_gear/) |

## Локальная сборка `.3mf`

Файлы `.3mf` не хранятся в Git и собираются локально за доли секунды:

```bash
uv run python scripts/build_assets.py --low-poly
```

Результат сохраняется в `assets/low_poly/<name>/<name>.3mf`.
