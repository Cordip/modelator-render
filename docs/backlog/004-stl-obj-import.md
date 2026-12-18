# 004 — Импорт STL (binary/ASCII) и OBJ мешей

- **Статус**: `open`
- **Приоритет**: Низкий (v0.4+ / по запросу; текущий фокус — `.3mf`)
- **Область**: `crates/render-core` / `packages/modelator-render` / CLI

## Контекст

Сейчас `modelator-render` сфокусирован на формате **`.3mf`** (включая `<components>`, матрицы трансформаций, единицы измерения, `<basematerials>` и `<m:colorgroup>`), а также на прямом приёме треугольных мешей из памяти (`Scene.from_mesh` / `Scene.from_buffers` / `Scene.from_parts`).

Для внешних CAD/3D-инструментов и готовых датасетов в будущем может понадобиться чтение классических форматов **STL** (binary и ASCII) и **Wavefront OBJ** (`v`, `f` с триангуляцией N-гонов, `o`/`g` как детали) напрямую в чистом Rust без сторонних C-библиотек.

## Что нужно будет реализовать

1. Потоковые парсеры `crates/render-core/src/stl.rs` и `crates/render-core/src/obj.rs` с жёсткими лимитами на число вершин/треугольников и валидацией конечности координат (аналогично `ParseLimits` в `threemf.rs`).
2. `Scene.from_stl(path)` / `Scene.from_obj(path)` и универсальный `Scene.from_file(path)` с определением формата по расширению/сигнатуре.
3. Поддержка `.stl` / `.obj` в CLI-командах `inspect`, `blueprint`, `views`, `camera`, `check`.
4. Позитивные, краевые и негативные тесты (бинарный/ASCII STL, обрезанный файл, N-gon и отрицательные индексы OBJ).
