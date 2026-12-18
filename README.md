<h1 align="center">modelator-render</h1>

<p align="center">
  <strong>Быстрый pure-CPU рендерер <code>.3mf</code> и треугольных мешей на Rust + PyO3 (<code>abi3-py311</code>) для Python и ИИ-агентов.</strong><br>
  Без GPU, OpenGL, X11, EGL, Blender и внешних системных зависимостей.
</p>

<p align="center">
  <a href="https://github.com/Cordip/modelator-render/actions/workflows/ci.yml"><img src="https://github.com/Cordip/modelator-render/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://pypi.org/project/modelator-render/"><img src="https://img.shields.io/pypi/v/modelator-render.svg" alt="PyPI version"></a>
  <a href="https://pypi.org/project/modelator-render/"><img src="https://img.shields.io/pypi/pyversions/modelator-render.svg" alt="Python versions"></a>
  <a href="https://github.com/Cordip/modelator-render/releases/latest"><img src="https://img.shields.io/github/v/release/Cordip/modelator-render" alt="GitHub release"></a>
  <a href="LICENSE-MIT"><img src="https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg" alt="License: MIT OR Apache-2.0"></a>
</p>

<p align="center">
  <a href="#сравнение-рендера-blender-53-vs-modelator_render">Сравнение</a> ·
  <a href="#возможности">Возможности</a> ·
  <a href="#установка">Установка</a> ·
  <a href="#python-api">Python API</a> ·
  <a href="#cli-и-agent-skill">CLI &amp; Agent Skill</a> ·
  <a href="#структура-репозитория">Структура</a> ·
  <a href="#документация">Документация</a> ·
  <a href="#лицензия">Лицензия</a>
</p>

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

Полный каталог всех 11 ассетов ([`high_poly`](assets/high_poly/) и [`low_poly`](assets/low_poly/), чертежи 2×2 с CAD-сеткой и крупные планы 19.73M Ultra) см. в [assets/README.md](assets/README.md). Исходные скрипты сборки моделей вынесены в [`examples/low_poly/`](examples/low_poly/README.md) и [`examples/high_poly/`](examples/high_poly/README.md) (все `high_poly`-модели сделаны в Blender).

---

## Возможности

- **Чертёжный рендер (3 проекции в едином масштабе)** — `front`, `right`, `top` (+ `back`, `left`, `bottom`, `iso`, `iso_back`) в правой системе координат с осью **Z вверх** (миллиметры).
- **Сводный чертёжный лист 2×2 (`render_blueprint`)** — `FRONT | RIGHT / TOP | ISO` с бледной миллиметровой сеткой (`show_grid=True`, автошаг `1 / 2 / 5 × 10^k` мм, оси `X=0/Y=0/Z=0`, линейки и габариты) и **собственным контурным шрифтом на кривых Безье** на чистом Rust (с хинтингом для мелких линеек, без сторонних `.ttf` и системных шрифтов).
- **Свободная камера для ИИ-агента (`Camera`)** — `Camera.look_at`, `Camera.orbit`, `Camera.focus_box` (авто-зум на стык `Joint = {min, max}`), `Camera.preset`.
- **Кастомный свет (`Light`) и 3D-сечения (`ClipPlane`)** — пресеты освещения (`cad`, `top`, `front`, `dramatic`, `flat`) или произвольный свет в координатах камеры / мира, а также разрез модели плоскостью (`ClipPlane.axis("y", 0.0)`, `ClipPlane.from_point_normal(...)`) с выделением внутренних стенок — работают одинаково в `raster` и `bvh4`.
- **Строгая работа с `.3mf`, цветами и геометрией**:
  - Потоковый импорт/экспорт `.3mf` (`_rels/.rels`, автоконвертация `unit` в мм, `<components>`, round-trip `verify=True`).
  - Поддержка **встроенных цветов `.3mf`** (`<basematerials>` и `<m:colorgroup>`, пообъектные `pid`/`pindex` и потреугольные `pid`/`p1`/`p2`/`p3`) с сохранением при экспорте.
  - Валидация геометрии и 3D-детектор Z-fighting (`scene.detect_z_fighting()`).
- **Два чистых Rust CPU-бэкенда** — потоковый SIMD Visibility-Buffer растеризатор (`26.6` fixed-point, RGSS-4 / SSAA 4×4, мешлеты, Early-Z, CAD Cavity) и pure-Rust 4-wide SIMD `BVH4` ray-caster для многомиллионных мешей (`backend="auto" | "raster" | "bvh4"`).

---

## Установка

### Быстрая установка из PyPI (без Rust и Visual Studio)

Готовые бинарные колёса (`abi3-py311` — Python 3.11, 3.12, 3.13+) публикуются на **[PyPI](https://pypi.org/project/modelator-render/)** и в **[GitHub Releases](https://github.com/Cordip/modelator-render/releases/latest)** для **Windows (x64)**, **Linux (x86_64 / aarch64)** и **macOS (arm64 / x86_64)**.

```bash
# Как библиотека Python (ноль runtime-зависимостей):
uv pip install modelator-render
# или: pip install modelator-render

# Как глобальная CLI-утилита `modelator-render`:
uv tool install modelator-render

# Или разовый запуск без установки:
uvx modelator-render --version
```

### Сборка из исходников

Для разработки понадобятся `git`, [`uv`](https://docs.astral.sh/uv/getting-started/installation/) (сам скачает Python ≥ 3.11), **Rust ≥ 1.88** (`rustup`/`cargo`) и системный C-линкер (`build-essential` на Linux, `xcode-select --install` на macOS, Visual Studio Build Tools на Windows).

<details>
<summary>Команды установки окружения (Linux / macOS / Windows)</summary>

- **`uv`**:
  - Linux / macOS / WSL2: `curl -LsSf https://astral.sh/uv/install.sh | sh`
  - Windows (PowerShell): `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`
- **Rust ≥ 1.88**:
  - Linux / macOS / WSL2: `curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh`
  - Windows (PowerShell): `winget install Rustlang.Rustup`
- **C-линкер**:
  - Ubuntu / Debian / WSL2: `sudo apt-get update && sudo apt-get install -y build-essential git`
  - macOS: `xcode-select --install`
  - Windows (PowerShell):
    ```powershell
    winget install Microsoft.VisualStudio.2022.BuildTools --override "--wait --passive --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"
    ```
- **Опционально Blender 4.2+ / 5.x**: нужен **только** для пересборки `high_poly` `.3mf`-примеров (`scripts/build_assets.py --high-poly`).

</details>

```bash
git clone https://github.com/Cordip/modelator-render.git
cd modelator-render
uv sync

# Проверка: тесты Rust + Python
cargo test -p modelator-render-core
uv run pytest
```

Сборка локальных `.3mf`-моделей (не хранятся в Git) и запуск примеров:

```bash
uv run python scripts/build_assets.py          # собрать low_poly (без Blender, < 1 сек)
uv run python scripts/build_assets.py --all    # собрать low_poly + high_poly (нужен Blender)

uv run python examples/01_quickstart_blueprint.py
uv run python examples/02_free_camera_agent.py
uv run python examples/03_parts_and_3mf.py
```

---

## Python API

> Полный гайд по интеграции (VLM + base64, FastAPI, Docker, буферы `float32`/`uint32`, бэкенды) см. в **[docs/api_integration.md](docs/api_integration.md)**.

```python
from modelator_render import Camera, ClipPlane, Light, Scene

# 1. Загружаем .3mf один раз (читает геометрию и встроенные цвета <basematerials>/<m:colorgroup>)
scene = Scene.from_3mf("assets/low_poly/l_bracket/l_bracket.3mf")

# 2. Проверяем Z-fighting между деталями
zf = scene.detect_z_fighting()
if zf["has_z_fighting"]:
    print("Конфликты:", zf["conflict_pairs"], zf["part_pairs"])

# 3. Сводный чертёж 2×2 (Front | Right / Top | Iso + сетка в мм)
scene.save_blueprint("out/blueprint.png", panel_width=512, panel_height=512, show_grid=True)

# 4. Свободные камеры + кастомный свет + 3D-разрез (параллельно за один вызов Rust)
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
    light=Light.preset("dramatic"),
    clip_plane=ClipPlane.axis("y", offset=0.0, section_tint=(210, 120, 105)),
)
```

---

## CLI и Agent Skill

Пакет поставляется с консольной утилитой `modelator-render` (компактный TOON-вывод на `stdout`, коды возврата `0`/`1`/`2`) и готовым **Agent Skill** ([`.agents/skills/modelator-render/SKILL.md`](.agents/skills/modelator-render/SKILL.md)).

```bash
modelator-render inspect model.3mf --z-fighting
modelator-render blueprint model.3mf --out sheet.png
modelator-render blueprint model.3mf --out section.png --clip y:0 --light dramatic
modelator-render views model.3mf --out renders/ --views front,right,top,iso --grid
modelator-render camera model.3mf --out joint.png --mode focus-box --box-min -20,-15,90 --box-max 20,15,120 --projection ortho
modelator-render check model.3mf
```

Чтобы подключить Agent Skill глобально для всех проектов на машине:

```bash
ln -s "$(pwd)/.agents/skills/modelator-render" ~/.agents/skills/modelator-render
```

---

## Структура репозитория

```text
modelator-render/
├── .agents/skills/modelator-render/  # Agent Skill (SKILL.md + references) для ИИ-агентов
├── .github/workflows/                # ci.yml (PR/push проверки) и release.yml (колёса + PyPI)
├── Cargo.toml / pyproject.toml       # Dual Workspace (Cargo + uv), единая версия 0.3.0
├── crates/render-core/               # Чистое Rust-ядро (0 C/C++ deps, собственный Bézier-шрифт, BVH4, 3MF)
├── packages/modelator-render/        # Python-пакет PyO3 abi3-py311 + CLI + тесты pytest
├── examples/                         # Примеры API (01..04), low_poly/ (Python) и high_poly/ (Blender)
├── assets/                           # Витрина превью (Blender vs modelator-render, blueprint 2×2; без .3mf в Git)
├── scripts/                          # build_assets.py (сборка .3mf локально) и benchmark_renderers.py
├── docs/                             # api_integration.md, архитектура, project_spec.md, backlog/, prompts/
├── AGENTS.md / CONTRIBUTING.md       # Руководства для ИИ-агентов и разработчиков
└── CHANGELOG.md / LICENSE-*          # История релизов и двойная лицензия MIT / Apache-2.0
```

---

## Документация

- **[docs/api_integration.md](docs/api_integration.md)** — полный гайд по Python API (встроенные цвета `.3mf`, `Light`, `ClipPlane`, VLM, FastAPI, Docker).
- **[examples/README.md](examples/README.md)** — примеры скриптов, [`examples/low_poly/`](examples/low_poly/README.md) и [`examples/high_poly/`](examples/high_poly/README.md) (Blender).
- **[assets/README.md](assets/README.md)** — полный каталог превью ([`high_poly`](assets/high_poly/) и [`low_poly`](assets/low_poly/)).
- **[docs/cpu_renderers_concepts.md](docs/cpu_renderers_concepts.md)** — архитектура CPU-рендерера (Visibility Buffer, SIMD RGSS-4, Fixed-point `26.6`, мешлеты, pure-Rust `BVH4`).
- **[docs/project_spec.md](docs/project_spec.md)** — спецификация команды и ТЗ.
- **[docs/backlog/INDEX.md](docs/backlog/INDEX.md)** — бэклог (CSG/`manifold3d`, галтели стыков, SubD, STL/OBJ).
- **[CHANGELOG.md](CHANGELOG.md)** · **[CONTRIBUTING.md](CONTRIBUTING.md)** · **[AGENTS.md](AGENTS.md)**.

---

## Лицензия

Двойная лицензия на ваш выбор:

- **MIT License** ([LICENSE-MIT](LICENSE-MIT))
- **Apache License, Version 2.0** ([LICENSE-APACHE](LICENSE-APACHE))
