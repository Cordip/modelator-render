"""Fast, low-memory CPU 3MF & mesh renderer for AI agents (Rust/PyO3)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from modelator_render import _native, models
from modelator_render.camera import ALL_VIEWS, BLUEPRINT_VIEWS, Camera
from modelator_render.options import (
    RGB,
    ClipPlane,
    Light,
    LightInput,
    resolve_clip_plane,
    resolve_light,
    validate_rgb,
)
from modelator_render.scene import PartInput, Scene, _validate_views_arg

__version__: str = _native.__version__

__all__ = [
    "ALL_VIEWS",
    "BLUEPRINT_VIEWS",
    "Camera",
    "ClipPlane",
    "Light",
    "Scene",
    "__version__",
    "models",
    "render",
    "render_3mf",
    "render_3mf_bytes",
    "render_blueprint",
    "render_camera",
    "render_cameras",
    "render_parts",
]


def render(
    vertices_or_mesh: Any,
    triangles: Any = None,
    views: Sequence[str] | None = None,
    width: int = 512,
    height: int = 512,
    padding: float = 0.15,
    ssaa: bool | int = True,
    backface_culling: bool = False,
    show_grid: bool = False,
    cavity: bool = True,
    background: RGB | None = None,
    base_color: RGB | None = None,
    backend: str = "auto",
    light: LightInput = None,
    clip_plane: ClipPlane | None = None,
) -> dict[str, bytes]:
    """Render a triangle mesh into orthographic PNG views.

    Supports both:
    - ``render(vertices, triangles, views=...)``
    - ``render({"vertices": ..., "triangles": ...}, views=...)`` (project spec ``render(mesh, views)``)

    All axis-aligned orthographic views share one exact scale derived from the model AABB.
    """
    if isinstance(vertices_or_mesh, Mapping):
        if triangles is not None:
            if views is not None:
                raise TypeError(
                    "render() received a mesh dict together with both positional second argument and views="
                )
            # Allow positional spec call: render(mesh_dict, ["front", "right", "top"])
            views = triangles
        if "mesh" in vertices_or_mesh and isinstance(vertices_or_mesh["mesh"], Mapping):
            mesh = vertices_or_mesh["mesh"]
        else:
            mesh = vertices_or_mesh
        verts = mesh["vertices"]
        tris = mesh["triangles"]
    else:
        if triangles is None:
            raise TypeError("render() requires either (vertices, triangles) or a mesh dict")
        verts = vertices_or_mesh
        tris = triangles

    view_list = _validate_views_arg(views)
    scene = Scene.from_mesh(verts, tris)
    return scene.render_views(
        views=view_list if view_list is not None else BLUEPRINT_VIEWS,
        width=width,
        height=height,
        padding=padding,
        ssaa=ssaa,
        backface_culling=backface_culling,
        show_grid=show_grid,
        cavity=cavity,
        background=validate_rgb(background, "background"),
        base_color=validate_rgb(base_color, "base_color"),
        backend=backend,
        light=light,
        clip_plane=clip_plane,
    )


def render_parts(
    parts: Sequence[PartInput],
    views: Sequence[str] | None = None,
    width: int = 512,
    height: int = 512,
    padding: float = 0.15,
    ssaa: bool | int = True,
    color_by_part: bool = True,
    backface_culling: bool = False,
    show_grid: bool = False,
    cavity: bool = True,
    background: RGB | None = None,
    base_color: RGB | None = None,
    backend: str = "auto",
    light: LightInput = None,
    clip_plane: ClipPlane | None = None,
) -> dict[str, bytes]:
    """Render multiple parts ``[(vertices, triangles), ...]`` or spec ``Part`` dicts in one shared scale."""
    view_list = _validate_views_arg(views)
    scene = Scene.from_parts(parts)
    return scene.render_views(
        views=view_list if view_list is not None else BLUEPRINT_VIEWS,
        width=width,
        height=height,
        padding=padding,
        ssaa=ssaa,
        color_by_part=color_by_part,
        backface_culling=backface_culling,
        show_grid=show_grid,
        cavity=cavity,
        background=validate_rgb(background, "background"),
        base_color=validate_rgb(base_color, "base_color"),
        backend=backend,
        light=light,
        clip_plane=clip_plane,
    )


def render_3mf(
    path: str | Path,
    views: Sequence[str] | None = None,
    width: int = 512,
    height: int = 512,
    padding: float = 0.15,
    ssaa: bool | int = True,
    color_by_part: bool = False,
    backface_culling: bool = False,
    show_grid: bool = False,
    cavity: bool = True,
    background: RGB | None = None,
    base_color: RGB | None = None,
    backend: str = "auto",
    light: LightInput = None,
    clip_plane: ClipPlane | None = None,
) -> dict[str, bytes]:
    """Render a ``.3mf`` file from disk into orthographic PNG views."""
    view_list = _validate_views_arg(views)
    return _native.render_3mf(
        path,
        views=view_list,
        width=width,
        height=height,
        padding=padding,
        ssaa=ssaa,
        color_by_part=color_by_part,
        backface_culling=backface_culling,
        show_grid=show_grid,
        cavity=cavity,
        background=validate_rgb(background, "background"),
        base_color=validate_rgb(base_color, "base_color"),
        backend=backend,
        light=resolve_light(light),
        clip_plane=resolve_clip_plane(clip_plane),
    )


def render_3mf_bytes(
    data: bytes | bytearray | memoryview,
    views: Sequence[str] | None = None,
    width: int = 512,
    height: int = 512,
    padding: float = 0.15,
    ssaa: bool | int = True,
    color_by_part: bool = False,
    backface_culling: bool = False,
    show_grid: bool = False,
    cavity: bool = True,
    background: RGB | None = None,
    base_color: RGB | None = None,
    backend: str = "auto",
    light: LightInput = None,
    clip_plane: ClipPlane | None = None,
) -> dict[str, bytes]:
    """Render a ``.3mf`` archive directly from in-memory bytes (``Model3MF.bytes``)."""
    view_list = _validate_views_arg(views)
    return _native.render_3mf_bytes(
        data,
        views=view_list,
        width=width,
        height=height,
        padding=padding,
        ssaa=ssaa,
        color_by_part=color_by_part,
        backface_culling=backface_culling,
        show_grid=show_grid,
        cavity=cavity,
        background=validate_rgb(background, "background"),
        base_color=validate_rgb(base_color, "base_color"),
        backend=backend,
        light=resolve_light(light),
        clip_plane=resolve_clip_plane(clip_plane),
    )


def render_camera(
    vertices: Any,
    triangles: Any,
    camera: Camera,
    *,
    width: int = 512,
    height: int = 512,
    padding: float = 0.15,
    ssaa: bool | int = True,
    backface_culling: bool = False,
    show_grid: bool = False,
    cavity: bool = True,
    background: RGB | None = None,
    base_color: RGB | None = None,
    backend: str = "auto",
    light: LightInput = None,
    clip_plane: ClipPlane | None = None,
) -> bytes:
    """One-shot free-camera render for a single mesh."""
    return Scene.from_mesh(vertices, triangles).render_camera(
        camera,
        width=width,
        height=height,
        padding=padding,
        ssaa=ssaa,
        backface_culling=backface_culling,
        show_grid=show_grid,
        cavity=cavity,
        background=validate_rgb(background, "background"),
        base_color=validate_rgb(base_color, "base_color"),
        backend=backend,
        light=light,
        clip_plane=clip_plane,
    )


def render_cameras(
    vertices: Any,
    triangles: Any,
    cameras: Mapping[str, Camera],
    *,
    width: int = 512,
    height: int = 512,
    padding: float = 0.15,
    ssaa: bool | int = True,
    backface_culling: bool = False,
    show_grid: bool = False,
    cavity: bool = True,
    background: RGB | None = None,
    base_color: RGB | None = None,
    backend: str = "auto",
    light: LightInput = None,
    clip_plane: ClipPlane | None = None,
) -> dict[str, bytes]:
    """One-shot parallel multi-camera render for a single mesh."""
    return Scene.from_mesh(vertices, triangles).render_cameras(
        cameras,
        width=width,
        height=height,
        padding=padding,
        ssaa=ssaa,
        backface_culling=backface_culling,
        show_grid=show_grid,
        cavity=cavity,
        background=validate_rgb(background, "background"),
        base_color=validate_rgb(base_color, "base_color"),
        backend=backend,
        light=light,
        clip_plane=clip_plane,
    )


def render_blueprint(
    source: Scene | str | Path | bytes | bytearray | memoryview,
    *,
    views: Sequence[str] = ("front", "right", "top", "iso"),
    panel_width: int = 512,
    panel_height: int = 512,
    padding: float = 0.15,
    ssaa: bool | int = True,
    color_by_part: bool = True,
    show_labels: bool = True,
    show_grid: bool = True,
    backface_culling: bool = False,
    cavity: bool = True,
    background: RGB | None = None,
    base_color: RGB | None = None,
    backend: str = "auto",
    light: LightInput = None,
    clip_plane: ClipPlane | None = None,
) -> bytes:
    """Render a combined 2x2 engineering drawing PNG from a ``Scene``, ``.3mf`` path, or bytes."""
    if isinstance(source, Scene):
        scene = source
    elif isinstance(source, (bytes, bytearray, memoryview)):
        scene = Scene.from_3mf_bytes(source)
    else:
        scene = Scene.from_3mf(source)
    return scene.render_blueprint(
        views=views,
        panel_width=panel_width,
        panel_height=panel_height,
        padding=padding,
        ssaa=ssaa,
        color_by_part=color_by_part,
        show_labels=show_labels,
        show_grid=show_grid,
        backface_culling=backface_culling,
        cavity=cavity,
        background=validate_rgb(background, "background"),
        base_color=validate_rgb(base_color, "base_color"),
        backend=backend,
        light=light,
        clip_plane=clip_plane,
    )
