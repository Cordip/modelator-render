# modelator-render

Быстрый CPU-рендерер `.3mf` и треугольных мешей на **Rust + PyO3 (`abi3-py311`)** для ИИ-агентов и Python-проектов (модуль проекта НГУ **modelator**, Dual Workspace: `Cargo workspace` + `uv workspace`). Работает полностью на CPU без GPU, OpenGL, X11, EGL и браузера и собирается автоматически одной командой `uv sync` (или ставится из готового `.whl`).

---

## Сравнение рендера: Blender 5.3 vs `modelator_render`

Все модели ниже отрендерены из одних и тех же `.3mf`-файлов с **абсолютно идентичной ортографической камеры и палитры деталей** (768×768). Слева — студийный рендер **Blender 5.3 (Cycles CPU, 3-точечный свет + OpenImageDenoise)**, справа — встроенный CPU-рендерер **`modelator_render` (Rust, свет верх-лево + Blinn-Phong/rim + умные тени CAD Cavity + SSAA 4×4)** без запуска Blender и внешних графических зависимостей.

<table>
  <thead>
    <tr>
      <th align="left" width="28%">Модель</th>
      <th align="center" width="36%">Blender 5.3 (Cycles CPU)</th>
      <th align="center" width="36%"><code>modelator_render</code> (Rust CPU)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="left"><strong>Мануальный кинообъектив</strong> (<a href="assets/high_poly/cinema_prime_lens/"><code>cinema_prime_lens</code></a>)<br>Кинооптика<br><code>98 × 85 × 81 мм</code><br>6 деталей · 318 624 tris</td>
      <td align="center"><img src="assets/high_poly/cinema_prime_lens/preview_blender.png" width="260" height="260" alt="Cinema Prime Lens — Blender 5.3 Cycles"></td>
      <td align="center"><img src="assets/high_poly/cinema_prime_lens/preview_modelator.png" width="260" height="260" alt="Cinema Prime Lens — modelator_render"></td>
    </tr>
    <tr>
      <td align="left"><strong>Промышленная фланцевая задвижка</strong> (<a href="assets/high_poly/flanged_gate_valve/"><code>flanged_gate_valve</code></a>)<br>Энергетика<br><code>220 × 150 × 260 мм</code><br>6 деталей · 321 022 tris</td>
      <td align="center"><img src="assets/high_poly/flanged_gate_valve/preview_blender.png" width="260" height="260" alt="Flanged Gate Valve — Blender 5.3 Cycles"></td>
      <td align="center"><img src="assets/high_poly/flanged_gate_valve/preview_modelator.png" width="260" height="260" alt="Flanged Gate Valve — modelator_render"></td>
    </tr>
    <tr>
      <td align="left"><strong>6-колёсный планетоход</strong> (<a href="assets/high_poly/planetary_rover/"><code>planetary_rover</code></a>)<br>Космос / робототехника<br><code>356 × 246 × 229 мм</code><br>6 деталей · 294 898 tris</td>
      <td align="center"><img src="assets/high_poly/planetary_rover/preview_blender.png" width="260" height="260" alt="Planetary Rover — Blender 5.3 Cycles"></td>
      <td align="center"><img src="assets/high_poly/planetary_rover/preview_modelator.png" width="260" height="260" alt="Planetary Rover — modelator_render"></td>
    </tr>
    <tr>
      <td align="left"><strong>Чугунная струбцина</strong> (<a href="assets/high_poly/c_clamp/"><code>c_clamp</code></a>)<br>Инструмент<br><code>102 × 23 × 150 мм</code><br>5 деталей · 247 364 tris</td>
      <td align="center"><img src="assets/high_poly/c_clamp/preview_blender.png" width="260" height="260" alt="C-Clamp — Blender 5.3 Cycles"></td>
      <td align="center"><img src="assets/high_poly/c_clamp/preview_modelator.png" width="260" height="260" alt="C-Clamp — modelator_render"></td>
    </tr>
    <tr>
      <td align="left"><strong>Космодесантник-штурмовик</strong> (<a href="assets/high_poly/space_trooper/"><code>space_trooper</code></a>)<br>Настольная миниатюра<br><code>73 × 72 × 110 мм</code><br>6 деталей · 324 018 tris</td>
      <td align="center"><img src="assets/high_poly/space_trooper/preview_blender.png" width="260" height="260" alt="Space Trooper — Blender 5.3 Cycles"></td>
      <td align="center"><img src="assets/high_poly/space_trooper/preview_modelator.png" width="260" height="260" alt="Space Trooper — modelator_render"></td>
    </tr>
    <tr>
      <td align="left"><strong>Осадный дредноут-шагоход</strong> (<a href="assets/high_poly/siege_dreadnought/"><code>siege_dreadnought</code></a>)<br>Настольная миниатюра<br><code>138 × 118 × 145 мм</code><br>7 деталей · 321k / <strong>19.73M tris</strong></td>
      <td align="center"><img src="assets/high_poly/siege_dreadnought/preview_blender.png" width="260" height="260" alt="Siege Dreadnought — Blender 5.3 Cycles"></td>
      <td align="center"><img src="assets/high_poly/siege_dreadnought/preview_modelator.png" width="260" height="260" alt="Siege Dreadnought — modelator_render"></td>
    </tr>
  </tbody>
</table>

Полный каталог всех 11 ассетов (разделённых на [`high_poly`](assets/high_poly/) и [`low_poly`](assets/low_poly/), с чертежами 2×2 с CAD-сеткой и крупными планами 19.73M Ultra) см. в [assets/README.md](assets/README.md).

---

## Структура репозитория

```text
modelator-render/
├── .agents/
│   └── skills/modelator-render/    # Agent Skill (SKILL.md + references) для ИИ-агентов
├── Cargo.toml                      # Root Cargo workspace (crates/*, packages/*)
├── pyproject.toml                  # Root uv workspace (packages/*)
├── crates/
│   └── render-core/                # Чистое Rust-ядро без PyO3 (cargo test, fontdue, CAD Cavity, BVH4)
│       ├── assets/                 # Встроенные 14 КБ подмножества DejaVuSansMono (Regular + Bold)
│       └── src/                    # math, mesh, meshlet, bvh, simd_rast, tile_rast, rasterizer, camera, grid, font, png_stream, threemf
├── packages/
│   └── modelator-render/           # Python-пакет (maturin + PyO3 abi3-py311)
│       ├── Cargo.toml              # Зависит от crates/render-core + pyo3
│       ├── pyproject.toml          # maturin + uv cache-keys + sdist exclude
│       ├── src/lib.rs              # Тонкие PyO3-биндинги
│       ├── python/modelator_render/# Типизированный Python API (Scene, Camera, models, _native.pyi)
│       └── tests/                  # Позитивные, краевые и негативные тесты pytest
├── scripts/
│   ├── build_assets.py             # Сборка всех локальных .3mf на ПК пользователя (low_poly + high_poly)
│   └── benchmark_renderers.py      # Изолированные бенчмарки (raster vs bvh4, время и пиковый RSS)
├── assets/                         # Каталог 3D-ассетов с превью (без .3mf в Git)
│   ├── low_poly/<name>/            # Превью (Blender, modelator, blueprint) + README
│   └── high_poly/<name>/           # Превью (Blender, modelator, blueprint) + README
├── examples/                       # Примеры использования (чертежи, свободная камера, ТЗ-сценарий)
├── experiments/                    # R&D скрипты сборки hard-surface моделей в Blender
└── docs/                           # Гайд по API (api_integration.md), спецификация (project_spec.md), архитектура, backlog/ и prompts/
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

## Установка

### Быстрая установка из готового релиза (без Rust и Visual Studio)

На странице **[GitHub Releases](https://github.com/Cordip/modelator-render/releases/latest)** собираются готовые бинарные колёса (`.whl`, `abi3-py311` — один файл подходит сразу для Python 3.11, 3.12, 3.13+) для **Windows (x64)**, **Linux (x86_64 / aarch64)** и **macOS (arm64 / x86_64)**.

```bash
# Установить библиотеку из скачанного .whl (Rust и C-компилятор не нужны):
uv pip install modelator_render-*.whl

# Или установить сразу как глобальную CLI-утилиту `modelator-render`:
uv tool install modelator_render-*.whl
```

---

### Сборка из исходников

Для разработки и сборки из исходников понадобятся **3 обязательных компонента**: `git`, `uv` (сам скачает Python ≥ 3.11) и **Rust ≥ 1.88** (`rustup`/`cargo`) с системным C-линкером. GPU, OpenGL, X11 и системные библиотеки вроде Mesa/VTK **не требуются**.

### Шаг 1. Установите зависимости окружения

#### 1) `uv` (менеджер окружений и пакетов Python)

- **Linux / macOS / WSL2**:
  ```bash
  curl -LsSf https://astral.sh/uv/install.sh | sh
  ```
- **Windows (PowerShell)**:
  ```powershell
  powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
  ```
- Официальная страница: <https://docs.astral.sh/uv/getting-started/installation/>

> Python отдельно ставить не обязательно — `uv sync` при необходимости автоматически скачает управляемую сборку Python ≥ 3.11.

#### 2) Rust ≥ 1.88 (`rustup` + `cargo`)

- **Linux / macOS / WSL2**:
  ```bash
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
  source "$HOME/.cargo/env"
  ```
- **Windows (PowerShell)**:
  ```powershell
  winget install Rustlang.Rustup
  ```
  или скачайте установщик `rustup-init.exe` с <https://rustup.rs/>.
- Если Rust уже установлен, обновите его до актуальной стабильной версии (требуется `rustc >= 1.88`):
  ```bash
  rustup update stable
  ```

#### 3) Системный C-линкер (нужен для сборки Rust-модуля)

- **Ubuntu / Debian / WSL2**:
  ```bash
  sudo apt-get update && sudo apt-get install -y build-essential git
  ```
- **macOS**:
  ```bash
  xcode-select --install
  ```
- **Windows (PowerShell, через `winget`, без браузера)**:
  ```powershell
  winget install Microsoft.VisualStudio.2022.BuildTools --override "--wait --passive --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"
  ```
  Альтернативно: если ставили Rust через `rustup-init.exe`, установщик сам предложит поставить минимальные Visual Studio Build Tools автоматически; при необходимости их также можно скачать вручную с <https://visualstudio.microsoft.com/visual-cpp-build-tools/> (компонент **«Разработка классических приложений на C++» / Desktop development with C++**).

#### 4) Опционально: Blender 4.2+ / 5.x

Blender **не нужен** для работы `modelator-render`, тестов и `low_poly`-моделей. Он требуется **только** если вы хотите локально пересобрать `high_poly` `.3mf`-ассеты (`scripts/build_assets.py --all`) или рендерить эталонные сравнения в Cycles. Скачать: <https://www.blender.org/download/>.

#### Проверка перед сборкой

```bash
git --version      # любой актуальный git
uv --version       # uv >= 0.4
rustc --version    # rustc >= 1.88.0
cargo --version
```

---

### Шаг 2. Клонирование и сборка проекта

```bash
git clone https://github.com/Cordip/modelator-render.git
cd modelator-render
uv sync
```

Команда `uv sync` автоматически создаст `.venv`, подберёт Python ≥ 3.11 и соберёт Rust-расширение `modelator_render._native` в `release`-профиле через `maturin` (~15–30 сек при первой сборке).

### Шаг 3. Проверка работоспособности

```bash
# 1. Тесты чистого Rust-ядра (crates/render-core)
cargo test -p modelator-render-core

# 2. Тесты Python API, 3MF, камер, Z-fighting, raster и bvh4
uv run pytest

# 3. Быстрый smoke-тест рендера
uv run python -c "import modelator_render as mr; sc = mr.Scene.from_parts(mr.models.make_l_bracket()); print(sc, len(sc.render_blueprint()), 'bytes PNG')"
```

### Шаг 4. Сборка локальных `.3mf`-ассетов и запуск примеров

Файлы `.3mf` не хранятся в Git и при необходимости собираются локально одним скриптом:

```bash
uv run python scripts/build_assets.py          # собрать low_poly (без Blender, < 1 сек)
uv run python scripts/build_assets.py --all    # собрать low_poly + high_poly (нужен Blender)
```

Запуск готовых примеров и бенчмарков:

```bash
uv run python examples/01_quickstart_blueprint.py
uv run python examples/02_free_camera_agent.py
uv run python examples/03_parts_and_3mf.py
uv run python scripts/benchmark_renderers.py
```

---

## Как использовать (Python API)

> Подробное руководство по подключению пакета в сторонний проект, всем методам `Scene` / `Camera`, выбору `backend="auto" | "raster" | "bvh4"`, паттернам для ИИ-агентов (VLM + base64), FastAPI и Docker см. в **[docs/api_integration.md](docs/api_integration.md)**.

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

# Из нескольких деталей с автоматической раскраской (удобно проверять стыки):
pngs = mr.render_parts([blade, handle], color_by_part=True, show_grid=True)

# Из .3mf-файла или напрямую из bytes (Model3MF.bytes):
pngs = mr.render_3mf("assets/low_poly/shovel/shovel.3mf", color_by_part=True)
pngs = mr.render_3mf_bytes(raw_3mf_bytes, color_by_part=True)
```

### 2. Переиспользуемая сцена `Scene`, свободная камера и проверка стыков

```python
from modelator_render import Camera, Scene

# 1. Загружаем 3MF или меш один раз — ускоряющие структуры кэшируются внутри Scene
scene = Scene.from_3mf("assets/low_poly/l_bracket/l_bracket.3mf")

# 2. Проверяем Z-fighting между деталями
zf = scene.detect_z_fighting()
if zf["has_z_fighting"]:
    print("Конфликты:", zf["conflict_pairs"], zf["part_pairs"])

# 3. Сводный чертёж 2×2 (Front | Right / Top | Iso + координатная сетка в мм)
scene.save_blueprint("out/blueprint.png", panel_width=512, panel_height=512, show_grid=True)

# 4. Свободная расстановка камер агентом (параллельно за один вызов Rust)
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

## CLI-инструмент (`uv tool`) и Agent Skill

Пакет поставляется с консольной утилитой `modelator-render` (компактный TOON-вывод на `stdout`, коды возврата `0`/`1`/`2`) и готовым **Agent Skill** ([`.agents/skills/modelator-render/SKILL.md`](.agents/skills/modelator-render/SKILL.md)), чтобы любой ИИ-агент мог сам инспектировать и рендерить `.3mf`-модели через shell.

### Установка как глобальный CLI-инструмент

```bash
# 1) Из готового .whl со страницы GitHub Releases (без Rust и Visual Studio):
uv tool install modelator_render-*.whl

# 2) Из локального клона репозитория (сборка из исходников, нужен Rust >= 1.88):
uv tool install ./packages/modelator-render

# 3) Напрямую из GitHub (сборка из исходников, нужен Rust >= 1.88):
uv tool install "git+https://github.com/Cordip/modelator-render.git#subdirectory=packages/modelator-render"
```

### Основные команды CLI

```bash
modelator-render inspect model.3mf --z-fighting
modelator-render blueprint model.3mf --out sheet.png
modelator-render views model.3mf --out renders/ --views front,right,top,iso --grid
modelator-render camera model.3mf --out joint.png --mode focus-box --box-min -20,-15,90 --box-max 20,15,120 --projection ortho
modelator-render check model.3mf
```

### Подключение скилла для ИИ-агента

- Внутри этого репозитория скилл [`.agents/skills/modelator-render/SKILL.md`](.agents/skills/modelator-render/SKILL.md) подхватывается автоматически (Antigravity / Codex / Claude Code / OpenCode).
- Чтобы сделать скилл доступным во **всех** проектах на машине, скопируйте или подключите его глобально:
  ```bash
  # Например, через npx skills или симлинк в ~/.agents/skills/:
  ln -s "$(pwd)/.agents/skills/modelator-render" ~/.agents/skills/modelator-render
  ```

---

## Документация

- **[docs/api_integration.md](docs/api_integration.md)** — полный гайд по интеграции API (подключение в свой проект, `Scene`, `Camera`, Z-fighting, VLM/FastAPI/Docker).
- [docs/project_spec.md](docs/project_spec.md) — спецификация команды и ТЗ.
- [docs/cpu_renderers_concepts.md](docs/cpu_renderers_concepts.md) — архитектура CPU-рендерера (Visibility Buffer, SIMD RGSS-4, Fixed-point `26.6`, Hi-Z, мешлеты, pure-Rust `BVH4`) и замеры.
- [docs/backlog/INDEX.md](docs/backlog/INDEX.md) — бэклог (CSG/`manifold3d`, галтели стыков, SubD).
- [docs/prompts/blender_hard_surface_subd.md](docs/prompts/blender_hard_surface_subd.md) — эталонный промпт генерации hard-surface моделей.
- [assets/README.md](assets/README.md) — полный каталог ассетов ([`high_poly`](assets/high_poly/) и [`low_poly`](assets/low_poly/)).
