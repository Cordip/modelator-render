# Примеры `modelator-render`

В этой папке собраны:

1. **Скрипты использования Python API** (запускаются сразу после `uv sync`, без Blender):
   - [`01_quickstart_blueprint.py`](01_quickstart_blueprint.py) — базовый рендер чертежей (`front`, `right`, `top`) и сводного листа 2×2 с координатной сеткой.
   - [`02_free_camera_agent.py`](02_free_camera_agent.py) — свободная расстановка камер ИИ-агентом (`look_at`, `orbit`, `focus_box`, `preset`, SSAA 4×4).
   - [`03_parts_and_3mf.py`](03_parts_and_3mf.py) — работа с деталями, экспорт `.3mf` с round-trip проверкой и сценарий из ТЗ.
   - [`04_benchmark.py`](04_benchmark.py) — локальный замер скорости рендера.
2. **Примеры 3D-моделей**:
   - [`low_poly/`](low_poly/README.md) — процедурные модели на чистом Python (`modelator_render.models`, сборка без Blender).
   - [`high_poly/`](high_poly/README.md) — сложные hard-surface SubD-модели, **сделанные в Blender** (Python-скрипты `bpy` + визуальные референсы `reference.jpg`).

## Быстрый запуск

```bash
uv run python examples/01_quickstart_blueprint.py
uv run python examples/02_free_camera_agent.py
uv run python examples/03_parts_and_3mf.py

# Собрать все локальные .3mf модели:
uv run python scripts/build_assets.py          # только low_poly (без Blender)
uv run python scripts/build_assets.py --all    # low_poly + high_poly (нужен Blender)
```
