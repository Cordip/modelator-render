from __future__ import annotations

import os
from typing import Any, Sequence

RGB = tuple[int, int, int]
Vec3 = tuple[float, float, float]
PathLikeStr = str | os.PathLike[str]


class NativeCamera:
    @staticmethod
    def preset(name: str, zoom: float = 1.0) -> NativeCamera: ...

    @staticmethod
    def look_at(
        position: Sequence[float],
        target: Sequence[float] | None = None,
        up: Sequence[float] = ...,
        projection: str = "perspective",
        fov_deg: float = 45.0,
        ortho_half_extent: float | None = None,
        near: float = 0.0,
    ) -> NativeCamera: ...

    @staticmethod
    def orbit(
        azimuth_deg: float,
        elevation_deg: float,
        target: Sequence[float] | None = None,
        distance: float | None = None,
        up: Sequence[float] | None = None,
        projection: str = "perspective",
        fov_deg: float = 45.0,
        zoom: float = 1.0,
        near: float = 0.0,
    ) -> NativeCamera: ...

    @staticmethod
    def focus_box(
        box_min: Sequence[float],
        box_max: Sequence[float],
        azimuth_deg: float = 35.0,
        elevation_deg: float = 25.0,
        projection: str = "perspective",
        fov_deg: float = 40.0,
        padding: float = 0.35,
    ) -> NativeCamera: ...


class NativeScene:
    @staticmethod
    def from_mesh(
        vertices: Any,
        triangles: Any,
        part_index: int = 0,
        name: str | None = None,
    ) -> NativeScene: ...

    @staticmethod
    def from_buffers(
        vertices: Any,
        triangles: Any,
        part_index: int = 0,
        name: str | None = None,
    ) -> NativeScene: ...

    @staticmethod
    def from_parts(
        parts: Sequence[tuple[Any, Any]],
        names: Sequence[str | None] | None = None,
    ) -> NativeScene: ...

    @staticmethod
    def from_3mf(path: PathLikeStr) -> NativeScene: ...

    @staticmethod
    def from_3mf_bytes(data: bytes | bytearray | memoryview) -> NativeScene: ...

    def to_3mf_bytes(self, verify: bool = True) -> bytes: ...

    def save_3mf(self, path: PathLikeStr, verify: bool = True) -> None: ...

    @property
    def vertex_count(self) -> int: ...

    @property
    def triangle_count(self) -> int: ...

    @property
    def part_count(self) -> int: ...

    @property
    def part_names(self) -> list[str | None]: ...

    @property
    def memory_bytes(self) -> int: ...

    @property
    def bounds(self) -> tuple[Vec3, Vec3]: ...

    @property
    def center(self) -> Vec3: ...

    @property
    def extents(self) -> Vec3: ...

    def detect_z_fighting(
        self,
        plane_tol: float = 0.15,
        angle_deg: float = 12.0,
        include_same_part: bool = False,
    ) -> dict[str, Any]: ...

    def render_views(
        self,
        views: Sequence[str] | None = None,
        width: int = 512,
        height: int = 512,
        padding: float = 0.15,
        ssaa: bool | int | None = None,
        color_by_part: bool = False,
        backface_culling: bool = False,
        show_grid: bool = False,
        cavity: bool = True,
        background: RGB | None = None,
        base_color: RGB | None = None,
        backend: str = "auto",
    ) -> dict[str, bytes]: ...

    def render_camera(
        self,
        camera: NativeCamera,
        width: int = 512,
        height: int = 512,
        padding: float = 0.15,
        ssaa: bool | int | None = None,
        color_by_part: bool = False,
        backface_culling: bool = False,
        show_grid: bool = False,
        cavity: bool = True,
        background: RGB | None = None,
        base_color: RGB | None = None,
        backend: str = "auto",
    ) -> bytes: ...

    def render_cameras(
        self,
        cameras: Sequence[tuple[str, NativeCamera]],
        width: int = 512,
        height: int = 512,
        padding: float = 0.15,
        ssaa: bool | int | None = None,
        color_by_part: bool = False,
        backface_culling: bool = False,
        show_grid: bool = False,
        cavity: bool = True,
        background: RGB | None = None,
        base_color: RGB | None = None,
        backend: str = "auto",
    ) -> dict[str, bytes]: ...

    def render_blueprint(
        self,
        views: Sequence[str] | None = None,
        panel_width: int = 512,
        panel_height: int = 512,
        padding: float = 0.15,
        ssaa: bool | int | None = None,
        color_by_part: bool = True,
        show_labels: bool = True,
        show_grid: bool = True,
        backface_culling: bool = False,
        cavity: bool = True,
        background: RGB | None = None,
        base_color: RGB | None = None,
        backend: str = "auto",
    ) -> bytes: ...


def render(
    vertices: Any,
    triangles: Any,
    views: Sequence[str] | None = None,
    width: int = 512,
    height: int = 512,
    padding: float = 0.15,
    ssaa: bool | int | None = None,
    backface_culling: bool = False,
    show_grid: bool = False,
    cavity: bool = True,
    background: RGB | None = None,
    base_color: RGB | None = None,
    backend: str = "auto",
) -> dict[str, bytes]: ...


def render_parts(
    parts: Sequence[tuple[Any, Any]],
    views: Sequence[str] | None = None,
    width: int = 512,
    height: int = 512,
    padding: float = 0.15,
    ssaa: bool | int | None = None,
    color_by_part: bool = True,
    backface_culling: bool = False,
    show_grid: bool = False,
    cavity: bool = True,
    background: RGB | None = None,
    base_color: RGB | None = None,
    backend: str = "auto",
) -> dict[str, bytes]: ...


def render_3mf(
    path: PathLikeStr,
    views: Sequence[str] | None = None,
    width: int = 512,
    height: int = 512,
    padding: float = 0.15,
    ssaa: bool | int | None = None,
    color_by_part: bool = False,
    backface_culling: bool = False,
    show_grid: bool = False,
    cavity: bool = True,
    background: RGB | None = None,
    base_color: RGB | None = None,
    backend: str = "auto",
) -> dict[str, bytes]: ...


def render_3mf_bytes(
    data: bytes | bytearray | memoryview,
    views: Sequence[str] | None = None,
    width: int = 512,
    height: int = 512,
    padding: float = 0.15,
    ssaa: bool | int | None = None,
    color_by_part: bool = False,
    backface_culling: bool = False,
    show_grid: bool = False,
    cavity: bool = True,
    background: RGB | None = None,
    base_color: RGB | None = None,
    backend: str = "auto",
) -> dict[str, bytes]: ...
