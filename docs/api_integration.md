# Гайд по интеграции API `modelator-render`

Полное руководство по подключению и использованию `modelator-render` в Python-проектах, бэкенд-сервисах и пайплайнах ИИ-агентов (VLM-инспекция 3D-геометрии и чертежей).

- **Чистый CPU без GPU/OpenGL/X11/EGL/браузера** — работает в минимальных Docker-контейнерах, WSL2, CI и headless-серверах.
- **Ноль runtime-зависимостей Python** — `modelator-render` не требует `numpy`, `trimesh`, `pyrender`, `matplotlib` или `Pillow` (но поддерживает `numpy.ndarray`, `memoryview` и `array.array` напрямую через Python buffer protocol).
- **Единицы и система координат** — миллиметры (`mm`), правая система координат, ось **Z вверх** (`front` смотрит вдоль `+Y`, `right` вдоль `-X`, `top` вдоль `-Z`).

---

## 1. Подключение пакета в свой проект

### Вариант A: Из PyPI (рекомендуется — без Rust и Visual Studio)

Готовые бинарные колёса (`abi3-py311`) для Windows, Linux и macOS опубликованы на **[PyPI](https://pypi.org/project/modelator-render/)**:

```bash
uv add modelator-render
# или: pip install modelator-render
```

### Вариант B: Внутри `uv`-проекта (из Git-репозитория, сборка из исходников)

Добавьте зависимость в `pyproject.toml` вашего сервиса (пакет живёт в подкаталоге `packages/modelator-render`):

```toml
[project]
dependencies = [
    "modelator-render",
]

[tool.uv.sources]
modelator-render = { git = "https://github.com/Cordip/modelator-render.git", subdirectory = "packages/modelator-render" }
```

Или по SSH:

```toml
[tool.uv.sources]
modelator-render = { git = "ssh://git@github.com/Cordip/modelator-render.git", subdirectory = "packages/modelator-render" }
```

Затем выполните:

```bash
uv sync
```

`uv` сам скачает нужную версию Python (≥ 3.11) и автоматически соберёт Rust-модуль `modelator_render._native` в `release`-режиме через `maturin` (на машине должен быть установлен `rustup`/`cargo` ≥ 1.88 и системный C-линкер — см. [инструкцию по установке в README](../README.md#установка)).

### Вариант C: Локальная path-зависимость (monorepo / соседняя папка)

```toml
[tool.uv.sources]
modelator-render = { path = "../modelator-render/packages/modelator-render", editable = true }
```

### Вариант D: Готовый `.whl` из GitHub Releases или локальная сборка (без Rust в runtime/Docker)

Готовые колёса для Windows, Linux и macOS публикуются на странице **[GitHub Releases](https://github.com/Cordip/modelator-render/releases/latest)** — для их установки не нужны ни Rust, ни Visual Studio Build Tools:

```bash
# Установка готового .whl из релиза:
uv pip install modelator_render-*.whl
# или через pip:
pip install modelator_render-*.whl
```

Или соберите `.whl` самостоятельно на build-стадии:

```bash
# На build-стадии (с установленным Rust + uv):
uv build --package modelator-render --wheel --out-dir dist/

# В финальном slim-образе (без Rust и компиляторов!):
pip install dist/modelator_render-*.whl
```

Благодаря `abi3-py311` один собранный wheel подходит сразу для Python 3.11, 3.12, 3.13+ на целевой ОС/архитектуре.

---

## 2. Архитектура интеграции с ИИ-агентом (VLM loop)

```mermaid
flowchart LR
    Agent["ИИ-агент / генератор 3D"] --> Geo["3MF bytes / меши деталей"]
    Geo --> Scene["Scene.from_3mf_bytes / Scene.from_parts"]
    Scene --> ZF["scene.detect_z_fighting()"]
    ZF -->|"Есть конфликты"| Focus["Camera.focus_box(bounds)"]
    Scene --> BP["scene.render_blueprint(show_grid=True)"]
    Scene --> Cams["scene.render_cameras({...})"]
    Focus --> Cams
    BP --> VLM["VLM (проверка размеров в мм, стыков, формы)"]
    Cams --> VLM
    VLM -->|"Правки в мм"| Agent
```

**Главное правило производительности:** всегда создавайте `Scene` **один раз** и переиспользуйте её для всех вызовов (`detect_z_fighting`, `render_blueprint`, `render_views`, `render_cameras`). Внутренние ускоряющие структуры (`Meshlets` и `BVH4`) лениво кэшируются внутри `Scene` и не перестраиваются между ракурсами.

---

## 3. Загрузка и экспорт геометрии (`Scene`)

### Способы создания `Scene`

| Метод | Входные данные | Когда использовать |
| :--- | :--- | :--- |
| `Scene.from_3mf(path)` | `str \| Path` | Потоковое чтение `.3mf` с диска без загрузки архива целиком в RAM Python |
| `Scene.from_3mf_bytes(data)` | `bytes \| bytearray \| memoryview` | Прямой приём `Model3MF.bytes` из памяти / HTTP / S3 |
| `Scene.from_parts(parts)` | `[(verts, tris), ...]` или `[PartDict, ...]` | Сборка из нескольких деталей (сохраняет `part_names` и цвета деталей) |
| `Scene.from_mesh(verts, tris)` | Списки Python или `float32`/`uint32` буферы | Один меш; автоматически определяет быстрый buffer-путь |
| `Scene.from_buffers(v_f32, i_u32)` | C-contiguous native-endian `float32` и `uint32` | Максимальная скорость для больших мешей (1M–20M tris) из `numpy` / `array.array` / `memoryview` |

#### Поддерживаемые форматы входных словарей (совместимость со спецификацией)

```python
from modelator_render import Scene

# 1. Пара списков / массивов:
scene = Scene.from_mesh(vertices, triangles, name="body")

# 2. Несколько деталей (кортежи или словари Part с опциональным id и вложенным mesh):
scene = Scene.from_parts([
    {"id": "blade", "mesh": {"vertices": v_blade, "triangles": t_blade}},
    {"id": "handle", "vertices": v_handle, "triangles": t_handle},
    (v_collar, t_collar),
])

# 3. Максимально быстрый ввод больших мешей (1D `(3*N,)` или 2D `(N, 3)` C-contiguous):
import array
verts_f32 = array.array("f", [0, 0, 0, 10, 0, 0, 0, 10, 0])
tris_u32 = array.array("I", [0, 1, 2])
scene = Scene.from_buffers(verts_f32, tris_u32)
```

> [!NOTE]
> Для `numpy.ndarray` используйте `np.ascontiguousarray(verts, dtype=np.float32)` и `np.ascontiguousarray(tris, dtype=np.uint32)` в нативном порядке байт (little-endian на x86_64/arm64). Не-нативный endianness и не-C-contiguous массивы явно отклоняются с `ValueError`.

### Метаданные `Scene`

```python
scene.vertex_count   # int — число вершин
scene.triangle_count # int — число треугольников
scene.part_count     # int — число логических деталей
scene.part_names     # list[str | None] — имена деталей из Part["id"] или 3MF <object name=...>
scene.bounds         # ((min_x, min_y, min_z), (max_x, max_y, max_z)) в мм
scene.center         # (cx, cy, cz) в мм
scene.extents        # (dx, dy, dz) габариты по X, Y, Z в мм
scene.memory_bytes   # int — точный объём heap-памяти в Rust (включая кэш meshlets/BVH4)
```

### Экспорт в `.3mf`

```python
# В память (bytes) с автоматической round-trip верификацией:
raw_3mf: bytes = scene.to_3mf_bytes(verify=True)

# Потоковая атомарная запись на диск (без материализации ZIP в RAM):
saved_path = scene.save_3mf("out/assembly.3mf", verify=True)
```

- Замкнутые ориентированные manifold-детали экспортируются с `type="model"`, открытые поверхности — с `type="surface"`.
- При `verify=True` архив перечитывается и сверяются число треугольников и AABB; при расхождении выбрасывается `ValueError("EXPORT_FAILED: ...")`.

---

## 4. Камеры (`Camera`)

Все ракурсы описываются объектом `Camera`:

```python
from modelator_render import Camera

# 1. Стандартные ортографические пресеты (front, right, top, back, left, bottom, iso, iso_back):
c_front = Camera.preset("front")
c_iso_zoom = Camera.preset("iso", zoom=1.4)

# 2. Произвольная камера LookAt (перспектива или ортография):
c_free = Camera.look_at(
    position=(220, -280, 180),
    target=(0, 0, 60),           # None -> центр модели
    up=(0, 0, 1),
    projection="perspective",    # или "orthographic"
    fov_deg=40.0,
    ortho_half_extent=None,      # только для orthographic (None -> авто-вписывание)
    near=0.0,                    # 0.0 -> адаптивный near-plane
)

# 3. Сферический облёт вокруг модели или заданной точки (корректные полюса ±90°):
c_orbit = Camera.orbit(
    azimuth_deg=35.0,            # 0°=front, 90°=right, 180°=back, -90°=left
    elevation_deg=25.0,          # +90°=top, -90°=bottom
    target=None,                 # None -> scene.center
    distance=None,               # None -> автоподбор дистанции по AABB
    projection="perspective",
    fov_deg=42.0,
    zoom=1.0,
)

# 4. Фокус на конкретный 3D-бокс (стык Joint = {min, max} или зона Z-fighting):
c_joint = Camera.focus_box(
    box_min=(-20, -20, 75),
    box_max=(20, 20, 115),
    azimuth_deg=35.0,
    elevation_deg=22.0,
    projection="perspective",
    fov_deg=38.0,
    padding=0.35,
)
```

---

## 5. Рендеринг и параметры качества

### Методы `Scene`

```python
# 1. Набор ортографических видов в едином масштабе -> dict[str, bytes] (PNG):
views = scene.render_views(
    views=["front", "right", "top", "iso"],
    width=640,
    height=640,
    padding=0.15,
    ssaa=2,                  # False/1 (без AA), True/2 (RGSS-4, default), 4 (SSAA 4x4)
    color_by_part=True,      # контрастная палитра деталей
    backface_culling=False,  # True ускоряет замкнутые меши с правильной ориентацией
    show_grid=True,          # миллиметровая сетка + линейки за моделью (только для ortho)
    cavity=True,             # направленное контактное затенение CAD Cavity
    background=(245, 247, 250),
    base_color=(148, 174, 206),
    backend="auto",          # "auto" | "raster" | "bvh4"
)

# 2. Сводный инженерный лист 2x2 (Front | Right / Top | Iso + сетка + габариты) -> bytes (PNG):
blueprint_png = scene.render_blueprint(
    views=("front", "right", "top", "iso"),
    panel_width=512,
    panel_height=512,
    show_labels=True,
    show_grid=True,
    color_by_part=True,
)

# 3. Один произвольный ракурс -> bytes (PNG):
shot_png = scene.render_camera(c_orbit, width=800, height=800, color_by_part=True)

# 4. Пакет произвольных камер параллельно за один вызов Rust -> dict[str, bytes]:
shots = scene.render_cameras(
    {"hero": c_orbit, "joint": c_joint, "top": Camera.preset("top")},
    width=640,
    height=640,
    color_by_part=True,
)

# 5. Атомарное сохранение на диск:
scene.save_views("out/views", prefix="v1_", views=["front", "right", "top"], show_grid=True)
scene.save_blueprint("out/blueprint.png", panel_width=512, panel_height=512)
```

### Одноразовые функции верхнего уровня

Для быстрых скриптов и совместимости с контрактом `render(mesh, views)` из ТЗ доступны функции прямо в `modelator_render`:

```python
import modelator_render as mr

pngs = mr.render({"vertices": v, "triangles": t}, views=["front", "right", "top"])
pngs = mr.render_parts([part_a, part_b], color_by_part=True, show_grid=True)
pngs = mr.render_3mf("model.3mf", views=["front", "right", "top", "iso"])
pngs = mr.render_3mf_bytes(raw_bytes, color_by_part=True)
png  = mr.render_camera(v, t, Camera.orbit(35, 25))
pngs = mr.render_cameras(v, t, {"a": Camera.orbit(35, 25), "b": Camera.orbit(-145, 20)})
bp   = mr.render_blueprint("model.3mf", panel_width=512, panel_height=512)
```

### Выбор бэкенда (`backend`) и режима сглаживания (`ssaa`)

| Параметр | Значения | Рекомендация |
| :--- | :--- | :--- |
| `ssaa` | `1` / `False` | Максимальная скорость для черновых превью |
| `ssaa` | `2` / `True` *(по умолчанию)* | **RGSS-4** — оптимальный баланс качества и скорости для VLM и чертежей |
| `ssaa` | `4` | **SSAA 4×4 (16 сэмплов)** — финальные презентационные рендеры и мелкие фаски |
| `backend` | `"auto"` *(по умолчанию)* | Автовыбор: потоковый растеризатор для обычных сцен и `bvh4` для сверхплотных (≥ 8M tris, серии ракурсов) |
| `backend` | `"raster"` | Принудительно фиксированная сетка `26.6` + Visibility Buffer + SIMD RGSS-4 + Meshlets + Early-Z |
| `backend` | `"bvh4"` | Принудительно pure-Rust 4-wide SIMD BVH ray-caster (выгоден при многократных рендерах сцен ≥ 3–5M tris) |

### Встроенные цвета `.3mf`, кастомный свет (`Light`) и сечения (`ClipPlane`)

1. **Встроенные цвета `.3mf` (`<basematerials>` и `<m:colorgroup>`)** читаются автоматически (в том числе пообъектные `pid`/`pindex` и потреугольные `pid`/`p1`/`p2`/`p3`) и сохраняются при экспорте `to_3mf_bytes` / `save_3mf`. При `color_by_part=False` и `base_color=None` рендерер использует цвета из файла; наличие цветов можно проверить через `scene.has_embedded_colors` и `scene.part_colors`. Также цвет можно задавать прямо в словарях `Part`: `{"id": "housing", "vertices": v, "triangles": t, "color": (72, 130, 196)}`.
2. **Кастомное освещение (`Light`)** работает одинаково в `raster` и `bvh4`:
   ```python
   from modelator_render import Light

   # Готовые пресеты: "cad", "top", "front", "dramatic", "flat"
   png = scene.render_camera(cam, light="dramatic")

   # Собственный свет (в координатах камеры или в мировых Z-up при world_space=True)
   rig = Light.custom(key_dir=(1.0, -1.5, 2.0), world_space=True, specular=0.25, rim=0.08)
   shots = scene.render_cameras(cams, light=rig)
   ```
3. **3D-сечение плоскостью (`ClipPlane`)** позволяет разрезать модель и увидеть внутренние стенки и полости (внутренние обратные грани автоматически подсвечиваются приглушённым оттенком или заданным `section_tint`):
   ```python
   from modelator_render import ClipPlane

   # Разрез по оси Y=0 (оставляет Y >= 0; flip=True оставляет Y <= 0)
   cut = ClipPlane.axis("y", offset=0.0, section_tint=(210, 120, 105))
   sheet = scene.render_blueprint(panel_width=512, panel_height=512, clip_plane=cut)

   # Произвольная плоскость через точку и нормаль
   diag_cut = ClipPlane.from_point_normal(point=(0, 0, 50), normal=(1, 1, 0))
   ```

---

## 6. Проверка Z-fighting и авто-зум на дефект

Перед отправкой модели на печать или в VLM удобно программно проверить компланарные перекрытия между деталями:

```python
report = scene.detect_z_fighting(
    plane_tol=0.15,          # допуск расстояния между плоскостями, мм
    angle_deg=12.0,          # максимальный угол между нормалями, градусы
    include_same_part=False, # False — только стыки между разными деталями
)

if report["has_z_fighting"]:
    print(f"Найдено {report['conflict_pairs']} конфликтов в парах деталей: {report['part_pairs']}")
    bmin, bmax = report["bounds"]
    zoom_cam = Camera.focus_box(bmin, bmax, azimuth_deg=35, elevation_deg=25, padding=0.4)
    closeup_png = scene.render_camera(zoom_cam, width=640, height=640, color_by_part=True)
```

Структура ответа `detect_z_fighting(...)`:
- `has_z_fighting: bool`
- `conflict_pairs: int` — число конфликтующих пар треугольников
- `part_pairs: list[tuple[int, int]]` — 0-based индексы конфликтующих деталей в `Scene`
- `bounds: tuple[Vec3, Vec3] | None` — мировой AABB (мм) всех конфликтующих вершин

---

## 7. Готовые паттерны интеграции

### Паттерн 1: Отправка чертежа и ракурсов в VLM (OpenAI / Gemini / Anthropic)

```python
import base64
from modelator_render import Camera, Scene


def to_data_uri(png_bytes: bytes) -> str:
    b64 = base64.b64encode(png_bytes).decode("ascii")
    return f"data:image/png;base64,{b64}"


def build_vlm_inspection_payload(model_3mf_bytes: bytes) -> dict:
    scene = Scene.from_3mf_bytes(model_3mf_bytes)
    zf = scene.detect_z_fighting()

    blueprint = scene.render_blueprint(
        panel_width=512,
        panel_height=512,
        ssaa=2,
        color_by_part=True,
        show_grid=True,
        cavity=True,
    )

    cameras = {
        "hero_front": Camera.orbit(35, 22, fov_deg=38),
        "hero_back": Camera.orbit(-145, 22, fov_deg=38),
    }
    if zf["has_z_fighting"] and zf["bounds"] is not None:
        bmin, bmax = zf["bounds"]
        cameras["z_fight_closeup"] = Camera.focus_box(bmin, bmax, azimuth_deg=35, elevation_deg=25)

    shots = scene.render_cameras(cameras, width=640, height=640, color_by_part=True)

    return {
        "metadata": {
            "parts": scene.part_names,
            "extents_mm": scene.extents,
            "triangles": scene.triangle_count,
            "z_fighting": zf,
        },
        "images": {
            "blueprint": to_data_uri(blueprint),
            **{k: to_data_uri(v) for k, v in shots.items()},
        },
    }
```

### Паттерн 2: Многопоточный HTTP-сервис (FastAPI / asyncio)

Все тяжёлые вызовы `modelator_render` (парсинг `.3mf`, экспорт `.3mf`, рендер и `detect_z_fighting`) **отпускают Python GIL** (`py.allow_threads(...)`), поэтому безопасно и эффективно выполняются в пуле потоков без блокировки event loop:

```python
import asyncio
from fastapi import FastAPI, Response, UploadFile
from modelator_render import Scene

app = FastAPI()


def _render_sync(raw_3mf: bytes) -> bytes:
    scene = Scene.from_3mf_bytes(raw_3mf)
    return scene.render_blueprint(panel_width=512, panel_height=512, ssaa=2, show_grid=True)


@app.post("/render/blueprint")
async def render_blueprint_endpoint(file: UploadFile) -> Response:
    raw = await file.read()
    png = await asyncio.to_thread(_render_sync, raw)
    return Response(content=png, media_type="image/png")
```

### Паттерн 3: Обработка ошибок

Библиотека строго валидирует входные данные и никогда не «падает» на битых файлах:
- `ValueError` — невалидные параметры камеры/рендера (`width=0`, `fov_deg >= 180`, неизвестный `view` или `backend`), битый `.3mf` (неверный ZIP/XML, циклические `<components>`, превышение лимитов декомпрессии/вершин, вырожденные треугольники или NaN/Inf), неверный endianness/форма буфера, ошибка `EXPORT_FAILED` при `verify=True`.
- `TypeError` — передана строка вместо списка в `views`, несовместимые типы аргументов `render(...)`.
- `FileNotFoundError` / `OSError` — отсутствующий файл или ошибка записи на диск.

---

## 8. Скрипты и примеры в репозитории

- [examples/01_quickstart_blueprint.py](../examples/01_quickstart_blueprint.py) — базовые 3 проекции и лист 2×2.
- [examples/02_free_camera_agent.py](../examples/02_free_camera_agent.py) — облёты `orbit`, свободная камера `look_at`, фокус на стыки `focus_box`.
- [examples/03_parts_and_3mf.py](../examples/03_parts_and_3mf.py) — сборка многодетальной сцены, экспорт/импорт `.3mf` и проверка Z-fighting.
- [examples/04_benchmark.py](../examples/04_benchmark.py) — быстрый замер на локальной машине.
- [scripts/benchmark_renderers.py](../scripts/benchmark_renderers.py) — стенд изолированных замеров `raster` vs `bvh4` (время + пиковый RSS).
