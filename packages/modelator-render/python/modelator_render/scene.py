"""High-level compiled 3D Scene API for fast, low-memory rendering."""

from __future__ import annotations

import os
import sys
import tempfile
from array import array
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from modelator_render._native import NativeScene
from modelator_render.camera import BLUEPRINT_VIEWS, Camera
from modelator_render.options import (
    RGB,
    ClipPlane,
    LightInput,
    resolve_clip_plane,
    resolve_light,
)

MeshTuple = tuple[Any, Any]
PartInput = MeshTuple | Mapping[str, Any]

_NATIVE_ENDIAN_PREFIX = "<" if sys.byteorder == "little" else ">"
_WRONG_ENDIAN_PREFIX = ">" if sys.byteorder == "little" else "<"


def _matches_typecode(code: str, itemsize: int, expected_type: str) -> bool:
    if code == expected_type:
        return True
    # Windows LLP64 exposes 4-byte uint32 as 'L'.
    return expected_type == "I" and code == "L" and itemsize == 4


def _validate_native_buffer(obj: Any, expected_type: str, label: str) -> bool:
    """Return True if `obj` is a valid C-contiguous native-endian buffer of `expected_type`
    ('f' for float32, 'I' for uint32). Raises ValueError on mismatched endianness or invalid shape."""
    if isinstance(obj, array):
        if not _matches_typecode(obj.typecode, obj.itemsize, expected_type):
            return False
        if len(obj) % 3 != 0:
            raise ValueError(f"1D {label} array length must be a multiple of 3, got {len(obj)}")
        return True

    if isinstance(obj, memoryview):
        fmt = obj.format
        norm_fmt = fmt.lstrip("@=<>!")
        if not _matches_typecode(norm_fmt, obj.itemsize, expected_type):
            return False
        if fmt.startswith(_WRONG_ENDIAN_PREFIX) or (fmt.startswith("!") and sys.byteorder != "big"):
            raise ValueError(
                f"Non-native byte order '{fmt}' is not supported for {label}; use native endianness"
            )
        if not obj.c_contiguous:
            raise ValueError(f"{label} memoryview must be C-contiguous")
        shape = obj.shape
        if shape is None:
            raise ValueError(f"{label} memoryview has no shape")
        if obj.ndim == 1:
            if shape[0] % 3 != 0:
                raise ValueError(f"1D {label} buffer length must be a multiple of 3, got {shape[0]}")
        elif obj.ndim == 2:
            if shape[1] != 3:
                raise ValueError(f"2D {label} buffer must have shape (N, 3), got {shape}")
        else:
            raise ValueError(f"{label} buffer must be 1D or 2D, got {obj.ndim}D")
        return True

    # Duck-type numpy.ndarray without requiring numpy as a dependency.
    dtype = getattr(obj, "dtype", None)
    flags = getattr(obj, "flags", None)
    if dtype is not None and flags is not None:
        expected_name = "float32" if expected_type == "f" else "uint32"
        if getattr(dtype, "name", str(dtype)) != expected_name:
            return False
        bo = getattr(dtype, "byteorder", "=")
        if bo == _WRONG_ENDIAN_PREFIX:
            raise ValueError(
                f"Non-native byte order '{dtype}' is not supported for {label}; convert to native endianness"
            )
        if not bool(getattr(flags, "c_contiguous", False)):
            raise ValueError(f"{label} ndarray must be C-contiguous")
        arr_shape: tuple[int, ...] = tuple(getattr(obj, "shape", ()))
        if len(arr_shape) == 1:
            if arr_shape[0] % 3 != 0:
                raise ValueError(f"1D {label} ndarray length must be a multiple of 3, got {arr_shape[0]}")
        elif len(arr_shape) == 2:
            if arr_shape[1] != 3:
                raise ValueError(f"2D {label} ndarray must have shape (N, 3), got {arr_shape}")
        else:
            raise ValueError(f"{label} ndarray must be 1D or 2D, got {len(arr_shape)}D")
        return True

    return False


def _validate_views_arg(views: Sequence[str] | None) -> list[str] | None:
    if views is None:
        return None
    if isinstance(views, (str, bytes)):
        raise TypeError("views must be a sequence of view names (e.g. ['front']), not a string")
    view_list = list(views)
    if not view_list:
        raise ValueError("views cannot be empty")
    return view_list


def _validate_safe_prefix(prefix: str) -> str:
    if prefix == "":
        return ""
    if "/" in prefix or "\\" in prefix or ".." in prefix or Path(prefix).name != prefix:
        raise ValueError(f"prefix must be a plain filename prefix without path separators: {prefix!r}")
    return prefix


def _atomic_write_bytes(path: Path, data: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    tmp_path = Path(tmp_name)
    f = None
    try:
        try:
            f = os.fdopen(fd, "wb")
        except BaseException:
            os.close(fd)
            raise
        with f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return path


def _unpack_part(part: PartInput) -> tuple[Any, Any, str | None, RGB | None]:
    if isinstance(part, Mapping):
        part_id = part.get("id")
        name = str(part_id) if part_id is not None else None
        raw_color = part.get("color")
        color: RGB | None = None
        if raw_color is not None:
            vals = tuple(int(c) for c in raw_color)
            if len(vals) != 3 or any(c < 0 or c > 255 for c in vals):
                raise ValueError(f"Part color must be 3 ints in 0..255, got {raw_color!r}")
            color = (vals[0], vals[1], vals[2])
        if "mesh" in part and isinstance(part["mesh"], Mapping):
            mesh = part["mesh"]
            return mesh["vertices"], mesh["triangles"], name, color
        return part["vertices"], part["triangles"], name, color
    if len(part) != 2:
        raise ValueError("Part tuple must be (vertices, triangles)")
    return part[0], part[1], None, None


class Scene:
    """Compiled compact 3D mesh scene stored in Rust memory.

    Load or build a ``Scene`` once, then render any number of orthographic blueprint views,
    combined drawing sheets with CAD mm grids, or custom free-camera angles without re-parsing geometry.
    """

    __slots__ = ("_native",)

    def __init__(self, native: NativeScene) -> None:
        self._native = native

    @classmethod
    def from_mesh(
        cls,
        vertices: Any,
        triangles: Any,
        *,
        part_index: int = 0,
        name: str | None = None,
    ) -> Scene:
        """Create a scene from ``(vertices, triangles)``.

        Accepts either standard Python sequences (``list[list[float]]`` / ``list[list[int]]``)
        or 1D ``(3*N,)`` / 2D ``(N, 3)`` C-contiguous native-endian ``float32`` / ``uint32``
        buffers (``array.array``, ``memoryview``, or ``numpy.ndarray``).
        """
        v_is_buf = _validate_native_buffer(vertices, "f", "vertices")
        t_is_buf = _validate_native_buffer(triangles, "I", "triangles")
        if v_is_buf and t_is_buf:
            return cls(NativeScene.from_buffers(vertices, triangles, part_index=int(part_index), name=name))
        return cls(NativeScene.from_mesh(vertices, triangles, part_index=int(part_index), name=name))

    @classmethod
    def from_buffers(
        cls,
        vertices_f32: Any,
        indices_u32: Any,
        *,
        part_index: int = 0,
        name: str | None = None,
    ) -> Scene:
        """Direct ingestion from C-contiguous native-endian ``float32`` vertices and ``uint32`` indices."""
        if not _validate_native_buffer(vertices_f32, "f", "vertices"):
            raise ValueError("vertices_f32 must be a C-contiguous native-endian float32 buffer")
        if not _validate_native_buffer(indices_u32, "I", "triangles"):
            raise ValueError("indices_u32 must be a C-contiguous native-endian uint32 buffer")
        return cls(NativeScene.from_buffers(vertices_f32, indices_u32, part_index=int(part_index), name=name))

    @classmethod
    def from_parts(cls, parts: Sequence[PartInput]) -> Scene:
        """Create a multi-part scene from ``[(vertices, triangles), ...]`` or spec ``Part`` dicts."""
        if not parts:
            raise ValueError("parts cannot be empty")
        unpacked: list[tuple[Any, Any]] = []
        names: list[str | None] = []
        colors: list[RGB | None] = []
        for p in parts:
            v, t, name, color = _unpack_part(p)
            unpacked.append((v, t))
            names.append(name)
            colors.append(color)
        any_colors = any(c is not None for c in colors)
        return cls(NativeScene.from_parts(unpacked, names=names, colors=colors if any_colors else None))

    @classmethod
    def from_3mf(cls, path: str | Path) -> Scene:
        """Stream-parse a ``.3mf`` file from disk directly into compact Rust memory."""
        return cls(NativeScene.from_3mf(path))

    @classmethod
    def from_3mf_bytes(cls, data: bytes | bytearray | memoryview) -> Scene:
        """Stream-parse a ``.3mf`` ZIP archive directly from in-memory bytes."""
        return cls(NativeScene.from_3mf_bytes(data))

    def to_3mf_bytes(self, *, verify: bool = True) -> bytes:
        """Export this scene as a valid ``.3mf`` archive (millimeters, Z-up).

        Closed oriented manifold parts are written with ``type="model"``; open meshes are
        written with ``type="surface"``. When ``verify=True`` (default), re-opens the exported
        archive and checks that triangle count and bounding box match (raises
        ``ValueError('EXPORT_FAILED: ...')`` on mismatch).
        """
        return self._native.to_3mf_bytes(verify=verify)

    def save_3mf(self, path: str | Path, *, verify: bool = True) -> Path:
        """Stream-export and atomically save this scene as a ``.3mf`` file on disk
        without materializing the full compressed ZIP archive in RAM."""
        p = Path(path)
        self._native.save_3mf(p, verify=verify)
        return p

    @property
    def vertex_count(self) -> int:
        return self._native.vertex_count

    @property
    def triangle_count(self) -> int:
        return self._native.triangle_count

    @property
    def part_count(self) -> int:
        return self._native.part_count

    @property
    def part_names(self) -> list[str | None]:
        """Optional part IDs/names preserved from ``Part`` dicts or 3MF ``<object name=...>``."""
        return self._native.part_names

    @property
    def part_colors(self) -> list[RGB | None]:
        """Optional uniform RGB colors per part (from 3MF ``<basematerials>`` / ``<m:colorgroup>`` or ``Part['color']``)."""
        return self._native.part_colors

    @property
    def has_embedded_colors(self) -> bool:
        """True if any part or triangle carries embedded material/color-group colors."""
        return self._native.has_embedded_colors

    @property
    def memory_bytes(self) -> int:
        """Exact heap memory held by the compiled Rust mesh (bytes)."""
        return self._native.memory_bytes

    @property
    def bounds(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        return self._native.bounds

    @property
    def center(self) -> tuple[float, float, float]:
        return self._native.center

    @property
    def extents(self) -> tuple[float, float, float]:
        return self._native.extents

    def detect_z_fighting(
        self,
        *,
        plane_tol: float = 0.15,
        angle_deg: float = 12.0,
        include_same_part: bool = False,
    ) -> dict[str, Any]:
        """Detect near-coplanar overlapping triangles (potential Z-fighting) across parts.

        Returns a dict with ``has_z_fighting``, ``conflict_pairs``, ``part_pairs`` (0-based
        positions in ``Scene.parts``), and ``bounds`` (world-mm AABB covering all vertices of
        conflicting triangle pairs, or ``None``).
        """
        return self._native.detect_z_fighting(
            plane_tol=float(plane_tol),
            angle_deg=float(angle_deg),
            include_same_part=bool(include_same_part),
        )

    def render_views(
        self,
        views: Sequence[str] | None = BLUEPRINT_VIEWS,
        *,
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
        """Render orthographic views (default: ``front``, ``right``, ``top``) in one shared scale.

        Axis-aligned views share an exact common scale; ``iso``/``iso_back`` auto-fit all 8 AABB corners.
        Set ``show_grid=True`` to draw pale millimeter grid lines behind the model plus border rulers/tags.
        ``backend`` selects ``"auto"`` (default), ``"raster"``, or ``"bvh4"`` (pure-Rust SIMD ray-caster).
        """
        view_list = _validate_views_arg(views)
        return self._native.render_views(
            views=view_list,
            width=width,
            height=height,
            padding=padding,
            ssaa=ssaa,
            color_by_part=color_by_part,
            backface_culling=backface_culling,
            show_grid=show_grid,
            cavity=cavity,
            background=background,
            base_color=base_color,
            backend=backend,
            light=resolve_light(light),
            clip_plane=resolve_clip_plane(clip_plane),
        )

    def render_camera(
        self,
        camera: Camera,
        *,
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
    ) -> bytes:
        """Render a single PNG from an arbitrary free :class:`Camera`."""
        return self._native.render_camera(
            camera._native,
            width=width,
            height=height,
            padding=padding,
            ssaa=ssaa,
            color_by_part=color_by_part,
            backface_culling=backface_culling,
            show_grid=show_grid,
            cavity=cavity,
            background=background,
            base_color=base_color,
            backend=backend,
            light=resolve_light(light),
            clip_plane=resolve_clip_plane(clip_plane),
        )

    def render_cameras(
        self,
        cameras: Mapping[str, Camera],
        *,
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
        """Render multiple named free cameras in parallel in a single Rust call (preserving order)."""
        if not cameras:
            raise ValueError("cameras cannot be empty")
        native_list = [(name, cam._native) for name, cam in cameras.items()]
        return self._native.render_cameras(
            native_list,
            width=width,
            height=height,
            padding=padding,
            ssaa=ssaa,
            color_by_part=color_by_part,
            backface_culling=backface_culling,
            show_grid=show_grid,
            cavity=cavity,
            background=background,
            base_color=base_color,
            backend=backend,
            light=resolve_light(light),
            clip_plane=resolve_clip_plane(clip_plane),
        )

    def render_blueprint(
        self,
        views: Sequence[str] = ("front", "right", "top", "iso"),
        *,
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
        """Render a combined 2x2 engineering drawing PNG (Front | Right / Top | Iso).

        Includes pale CAD millimeter grid + edge coordinate rulers behind the three orthographic
        panels by default (``show_grid=True``).
        """
        view_list = _validate_views_arg(views)
        return self._native.render_blueprint(
            views=view_list,
            panel_width=panel_width,
            panel_height=panel_height,
            padding=padding,
            ssaa=ssaa,
            color_by_part=color_by_part,
            show_labels=show_labels,
            show_grid=show_grid,
            backface_culling=backface_culling,
            cavity=cavity,
            background=background,
            base_color=base_color,
            backend=backend,
            light=resolve_light(light),
            clip_plane=resolve_clip_plane(clip_plane),
        )

    def save_views(
        self,
        output_dir: str | Path,
        *,
        prefix: str = "",
        views: Sequence[str] | None = BLUEPRINT_VIEWS,
        **kwargs: Any,
    ) -> dict[str, Path]:
        """Render views and atomically save each as ``<prefix><view>.png`` inside ``output_dir``."""
        safe_prefix = _validate_safe_prefix(prefix)
        pngs = self.render_views(views=views, **kwargs)
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        paths: dict[str, Path] = {}
        for view, data in pngs.items():
            safe_view = _validate_safe_prefix(view)
            p = _atomic_write_bytes(out / f"{safe_prefix}{safe_view}.png", data)
            paths[view] = p
        return paths

    def save_blueprint(self, path: str | Path, **kwargs: Any) -> Path:
        """Render a 2x2 engineering blueprint sheet and atomically write it to ``path``."""
        return _atomic_write_bytes(Path(path), self.render_blueprint(**kwargs))

    def __repr__(self) -> str:
        ex, ey, ez = self.extents
        return (
            f"Scene(verts={self.vertex_count}, tris={self.triangle_count}, "
            f"parts={self.part_count}, size={ex:.1f}x{ey:.1f}x{ez:.1f}mm, "
            f"mem={self.memory_bytes / 1024:.1f}KB)"
        )
