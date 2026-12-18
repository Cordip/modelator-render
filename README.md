# modelator

Монорепозиторий проекта НГУ **modelator** (технологическое предпринимательство) в архитектуре **Dual Workspace (`Cargo workspace` + `uv workspace`)**.

Первый готовый модуль — **`modelator-render`**: CPU-рендерер `.3mf` и треугольных мешей на **Rust + PyO3 (`abi3-py311`)**. Работает полностью на CPU без GPU, OpenGL, X11, EGL и браузера и собирается автоматически одной командой `uv sync`.

---

## Сравнение рендера: Blender 5.3 vs `modelator_render`

Все модели ниже отрендерены из одних и тех же `.3mf`-файлов с **абсолютно идентичной ортографической камеры и палитры деталей** (768×768). Слева — студийный рендер **Blender 5.3 (Cycles CPU, 3-точечный свет + OpenImageDenoise)**, справа — встроенный CPU-рендерер **`modelator_render` (Rust, свет верх-лево + Blinn-Phong/rim + умные тени CAD Cavity + SSAA 4×4)** без запуска Blender и внешних графических зависимостей.

| Модель | Blender 5.3 (Cycles CPU) | `modelator_render` (Rust CPU) |
| :--- | :---: | :---: |
| **Мануальный кинообъектив** ([`cinema_prime_lens`](assets/high_poly/cinema_prime_lens/))<br>Кинооптика · `98 × 85 × 81 мм` · 6 деталей · 318 624 tris | <img src="assets/high_poly/cinema_prime_lens/preview_blender.png" width="320" alt="Cinema Prime Lens — Blender 5.3 Cycles"><br><sub>Blender 5.3 (Cycles) — студийные тени и AO</sub> | <img src="assets/high_poly/cinema_prime_lens/preview_modelator.png" width="320" alt="Cinema Prime Lens — modelator_render"><br><sub>modelator_render — зубья, бленда, блик и CAD Cavity</sub> |
| **Промышленная фланцевая задвижка** ([`flanged_gate_valve`](assets/high_poly/flanged_gate_valve/))<br>Энергетика · `220 × 150 × 260 мм` · 6 деталей · 321 022 tris | <img src="assets/high_poly/flanged_gate_valve/preview_blender.png" width="320" alt="Flanged Gate Valve — Blender 5.3 Cycles"><br><sub>Blender 5.3 (Cycles) — эталонная студийная светотень</sub> | <img src="assets/high_poly/flanged_gate_valve/preview_modelator.png" width="320" alt="Flanged Gate Valve — modelator_render"><br><sub>modelator_render — галтели, сатиновый блик и тени в стыках</sub> |
| **6-колёсный планетоход** ([`planetary_rover`](assets/high_poly/planetary_rover/))<br>Космос / робототехника · `356 × 246 × 229 мм` · 6 деталей · 294 898 tris | <img src="assets/high_poly/planetary_rover/preview_blender.png" width="320" alt="Planetary Rover — Blender 5.3 Cycles"><br><sub>Blender 5.3 (Cycles) — студийное освещение</sub> | <img src="assets/high_poly/planetary_rover/preview_modelator.png" width="320" alt="Planetary Rover — modelator_render"><br><sub>modelator_render — контрастная подвеска, протектор и антенна</sub> |
| **Чугунная струбцина** ([`c_clamp`](assets/high_poly/c_clamp/))<br>Инструмент · `102 × 23 × 150 мм` · 5 деталей · 247 364 tris | <img src="assets/high_poly/c_clamp/preview_blender.png" width="320" alt="C-Clamp — Blender 5.3 Cycles"><br><sub>Blender 5.3 (Cycles) — литой корпус и резьба</sub> | <img src="assets/high_poly/c_clamp/preview_modelator.png" width="320" alt="C-Clamp — modelator_render"><br><sub>modelator_render — карманы, галтели и витки резьбы</sub> |
| **Космодесантник-штурмовик** ([`space_trooper`](assets/high_poly/space_trooper/))<br>Настольная миниатюра · `73 × 72 × 110 мм` · 6 деталей · 324 018 tris | <img src="assets/high_poly/space_trooper/preview_blender.png" width="320" alt="Space Trooper — Blender 5.3 Cycles"><br><sub>Blender 5.3 (Cycles) — силовая броня, винтовка и ранец</sub> | <img src="assets/high_poly/space_trooper/preview_modelator.png" width="320" alt="Space Trooper — modelator_render"><br><sub>modelator_render — читаемые швы, Пикатинни и заклёпки</sub> |
| **Осадный дредноут-шагоход** ([`siege_dreadnought`](assets/high_poly/siege_dreadnought/))<br>Настольная миниатюра · `138 × 118 × 145 мм` · 7 деталей · 321k / **19.73M tris** | <img src="assets/high_poly/siege_dreadnought/preview_blender.png" width="320" alt="Siege Dreadnought — Blender 5.3 Cycles"><br><sub>Blender 5.3 (Cycles) — миниган, клешня и тактическая база</sub> | <img src="assets/high_poly/siege_dreadnought/preview_modelator.png" width="320" alt="Siege Dreadnought — modelator_render"><br><sub>modelator_render — также проверен на **19.73M tris** (355 МБ RAM)</sub> |

Полный каталог всех 11 ассетов (разделённых на [`high_poly`](assets/high_poly/) и [`low_poly`](assets/low_poly/), с чертежами 2×2 с CAD-сеткой и крупными планами 19.73M Ultra) см. в [assets/README.md](assets/README.md).

---

## Структура репозитория

```text
modelator/
├── Cargo.toml                      # Root Cargo workspace (crates/*, packages/*)
├── pyproject.toml                  # Root uv workspace (packages/*)
├── crates/
│   └── render-core/                # Чистое Rust-ядро без PyO3 (cargo test, fontdue, CAD Cavity)
│       ├── assets/                 # Встроенные 14 КБ подмножества DejaVuSansMono (Regular + Bold)
│       └── src/                    # math, mesh, camera, grid, font, png_stream, rasterizer, threemf
├── packages/
│   └── modelator-render/           # Python-пакет (maturin + PyO3 abi3-py311)
│       ├── Cargo.toml              # Зависит от crates/render-core + pyo3
│       ├── pyproject.toml          # maturin + uv cache-keys + sdist exclude
│       ├── src/lib.rs              # Тонкие PyO3-биндинги
│       ├── python/modelator_render/# Типизированный Python API (Scene, Camera, models, _native.pyi)
│       └── tests/                  # Позитивные, краевые и негативные тесты pytest
├── scripts/
│   └── build_assets.py             # Сборка всех локальных .3mf на ПК пользователя (low_poly + high_poly)
├── assets/                         # Каталог 3D-ассетов с превью (без .3mf в Git)
│   ├── low_poly/<name>/            # Превью (Blender, modelator, blueprint) + README
│   └── high_poly/<name>/           # Превью (Blender, modelator, blueprint) + README
├── examples/                       # Примеры использования (чертежи, свободная камера, ТЗ-сценарий)
├── experiments/                    # R&D скрипты сборки hard-surface моделей в Blender
└── docs/                           # Спецификация (project_spec.md), backlog/ и prompts/
```

---

## Возможности `modelator-render`

- **Автоматическая сборка Rust через `uv sync`** — настроен `maturin` (`profile = "release"`, `abi3-py311`) и `tool.uv.cache-keys` на `crates/render-core` и `packages/modelator-render`.
- **Чертёжный рендер (3 ортографических проекции в едином масштабе)** — `front`, `right`, `top` (плюс `back`, `left`, `bottom`, `iso`, `iso_back`) в правой системе координат с осью **Z вверх** (миллиметры, по спецификации проекта).
- **Инженерная координатная сетка (`show_grid=True`) и сглаженный шрифт (`fontdue`)** — бледная сетка с автоматическим шагом `1 / 2 / 5 × 10^k` мм за моделью, выделенные нулевые оси (`X=0, Y=0, Z=0`), линейки координат, сглаженная моноширинная типографика без системных шрифтов и CAD-бейджи для заголовков и габаритов.
- **Сводный чертёжный лист 2×2 (`render_blueprint`)** — объединяет `FRONT | RIGHT / TOP | ISO` в один PNG с разделителями, координатной сеткой, подписями и габаритами в мм.
- **CAD-освещение и умные тени (`cavity=True`)** — свет сверху-слева-спереди + мягкий Blinn-Phong specular и Fresnel rim + потоковый Screen-Space CAD Cavity (контактное затенение вогнутых стыков и лёгкая подсветка выпуклых рёбер без падающих теней и без ореолов на силуэтах).
- **Свободная камера для ИИ-агента (`Camera`)**:
  - `Camera.look_at(position, target, fov_deg=...)` — установка камеры в любую точку 3D-пространства (перспектива или ортография, с точным отсечением по ближней плоскости);
  - `Camera.orbit(azimuth_deg, elevation_deg, ...)` — сферический облёт вокруг модели или заданной точки (включая точные полюса `±90°`);
  - `Camera.focus_box(box_min, box_max, ...)` — автоматический зум на конкретный стык / буферную зону `Joint = {min, max}`;
  - `Camera.preset("front" | "right" | "top" | "iso")` — стандартные проекции.
- **Строгая работа с 3MF и геометрией**:
  - Потоковое чтение `.3mf` (`_rels/.rels` StartPart, автоматическая конвертация `unit` в мм, проверка циклов `<components>` и отражений матриц);
  - Экспорт в `.3mf` без потери точности координат, с группировкой деталей в `<components>` и опциональной round-trip проверкой (`verify=True`);
  - Строгая валидация треугольников (отклоняет неверные индексы, NaN/Inf и треугольники нулевой площади) + детектор Z-fighting `scene.detect_z_fighting(...)`.
- **Сглаживание без роста памяти** (`ssaa=1 | 2 | 4`): по умолчанию **RGSS-4**, для максимального качества доступен **`ssaa=4`** (4×4 = 16 сэмплов/пиксель).

---

## Быстрый старт

Требуются установленные `uv` и `rustup`/`cargo` (Rust ≥ 1.88, Python ≥ 3.11).

```bash
uv sync
```

Сборка локальных `.3mf`-ассетов (файлы `.3mf` не хранятся в Git и собираются на ПК пользователя):

```bash
uv run python scripts/build_assets.py          # собрать low_poly (без Blender)
uv run python scripts/build_assets.py --all    # собрать low_poly + high_poly (нужен Blender 5.x)
```

Запуск Rust-тестов ядра, Python-тестов и примеров:

```bash
cargo test -p modelator-render-core
uv run pytest
uv run python examples/01_quickstart_blueprint.py
uv run python examples/02_free_camera_agent.py
uv run python examples/03_parts_and_3mf.py
uv run python examples/04_benchmark.py
```

---

## Интеграция в Python

### 1. Базовый чертёжный рендер (по ТЗ `render(mesh, views) -> map<view, PNG>`)

```python
import modelator_render as mr

# Из словаря Mesh = {"vertices": ..., "triangles": ...} или пары (vertices, triangles):
pngs = mr.render(
    {"vertices": vertices, "triangles": triangles},
    views=["front", "right", "top"],
    width=512,
    height=512,
    show_grid=True,
)

# Из нескольких деталей с автоматической раскраской (удобно проверять стыки)
pngs = mr.render_parts([blade, handle], color_by_part=True, show_grid=True)

# Из .3mf-файла или напрямую из bytes (Model3MF.bytes)
pngs = mr.render_3mf("assets/low_poly/shovel/shovel.3mf", color_by_part=True)
pngs = mr.render_3mf_bytes(raw_3mf_bytes, color_by_part=True)
```

### 2. Свободная камера и переиспользуемая сцена `Scene` (для ИИ-агента)

```python
from modelator_render import Camera, Scene

# Парсим 3MF или меш один раз — дальше рендерим любые ракурсы без повторной загрузки
scene = Scene.from_3mf("assets/high_poly/flanged_gate_valve/flanged_gate_valve.3mf")

# Сводный чертёж 2x2 (Front | Right / Top | Iso + координатная сетка в мм) одним PNG:
sheet_png = scene.render_blueprint(panel_width=512, panel_height=512, color_by_part=True, show_grid=True)

# Свободная расстановка камер скриптом агента (параллельно за один вызов Rust):
shots = scene.render_cameras(
    {
        "overview": Camera.look_at((220, -300, 260), target=(0, 0, 160), fov_deg=42.0),
        "orbit_35": Camera.orbit(azimuth_deg=35, elevation_deg=25, fov_deg=45.0),
        "joint": Camera.focus_box((-18, -18, 78), (18, 18, 122), azimuth_deg=35, elevation_deg=20),
        "cad_top": Camera.preset("top"),
    },
    width=512,
    height=512,
    color_by_part=True,
)
```

---

## Документация

- [docs/project_spec.md](docs/project_spec.md) — спецификация команды и ТЗ.
- [docs/backlog/INDEX.md](docs/backlog/INDEX.md) — бэклог (CSG/`manifold3d`, галтели стыков, SubD).
- [docs/prompts/blender_hard_surface_subd.md](docs/prompts/blender_hard_surface_subd.md) — эталонный промпт генерации hard-surface моделей.
- [assets/README.md](assets/README.md) — полный каталог ассетов ([`high_poly`](assets/high_poly/) и [`low_poly`](assets/low_poly/)).
