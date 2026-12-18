"""Ergonomic lighting and 3D cross-section clipping helpers."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from modelator_render._native import NativeClipPlane, NativeLight

RGB = tuple[int, int, int]
Vec3 = Sequence[float]
LightPreset = Literal["cad", "top", "front", "dramatic", "flat"]
ClipAxis = Literal["x", "y", "z"]


def _vec3(v: Vec3, name: str) -> tuple[float, float, float]:
    if isinstance(v, (str, bytes, bytearray)):
        raise TypeError(f"{name} must be a 3-element numeric sequence, not {type(v).__name__}")
    raw = tuple(v)
    if len(raw) != 3:
        raise ValueError(f"{name} must contain exactly 3 numbers, got {len(raw)}")
    for x in raw:
        if isinstance(x, bool):
            raise TypeError(f"{name} coordinates must be numbers, not bool")
    return (float(raw[0]), float(raw[1]), float(raw[2]))


def _rgb(v: RGB | Sequence[int] | None, name: str) -> RGB | None:
    if v is None:
        return None
    if isinstance(v, (str, bytes, bytearray)):
        raise TypeError(f"{name} must be a 3-element RGB tuple, not {type(v).__name__}")
    raw = tuple(v)
    if len(raw) != 3:
        raise ValueError(f"{name} must be 3 integers in 0..255, got {v!r}")
    out: list[int] = []
    for c in raw:
        if isinstance(c, bool) or not isinstance(c, int):
            raise TypeError(f"{name} channels must be integers in 0..255, not {type(c).__name__}")
        if c < 0 or c > 255:
            raise ValueError(f"{name} must be 3 integers in 0..255, got {v!r}")
        out.append(c)
    return (out[0], out[1], out[2])


validate_rgb = _rgb


class Light:
    """Custom directional CAD lighting rig for ``Scene.render_*`` and ``render_*`` calls."""

    __slots__ = ("_native", "_repr")

    def __init__(self, native: NativeLight, repr_str: str) -> None:
        self._native = native
        self._repr = repr_str

    @classmethod
    def preset(cls, name: LightPreset | str = "cad") -> Light:
        """Select a built-in lighting preset: ``'cad'``, ``'top'``, ``'front'``, ``'dramatic'``, or ``'flat'``."""
        return cls(NativeLight.preset(name), f"Light.preset({name!r})")

    @classmethod
    def custom(
        cls,
        key_dir: Vec3 = (-0.4609772, 0.5611897, -0.6864553),
        *,
        fill_dir: Vec3 = (0.7196458, -0.249877, -0.6476812),
        world_space: bool = False,
        key_intensity: float = 0.62,
        fill_intensity: float = 0.19,
        ambient: float = 0.23,
        specular: float = 0.16,
        shininess: float = 16.0,
        rim: float = 0.055,
    ) -> Light:
        """Create a custom two-light CAD rig (camera-space by default, or world-space Z-up)."""
        k = _vec3(key_dir, "key_dir")
        f = _vec3(fill_dir, "fill_dir")
        native = NativeLight.custom(
            key_dir=k,
            fill_dir=f,
            world_space=bool(world_space),
            key_intensity=float(key_intensity),
            fill_intensity=float(fill_intensity),
            ambient=float(ambient),
            specular=float(specular),
            shininess=float(shininess),
            rim=float(rim),
        )
        return cls(native, f"Light.custom(key_dir={k}, world_space={world_space!r})")

    def __repr__(self) -> str:
        return self._repr


class ClipPlane:
    """World-space 3D cross-section clipping plane (``dot(normal, p) >= offset`` is kept)."""

    __slots__ = ("_native", "_repr")

    def __init__(self, native: NativeClipPlane, repr_str: str) -> None:
        self._native = native
        self._repr = repr_str

    @classmethod
    def axis(
        cls,
        axis: ClipAxis | str,
        offset: float = 0.0,
        *,
        flip: bool = False,
        section_tint: RGB | Sequence[int] | None = None,
    ) -> ClipPlane:
        """Cut the scene along an axis-aligned plane (``'x'``, ``'y'``, or ``'z'``).

        By default keeps ``coord >= offset``; set ``flip=True`` to keep ``coord <= offset``.
        """
        tint = _rgb(section_tint, "section_tint")
        native = NativeClipPlane.axis(axis, offset=float(offset), flip=bool(flip), section_tint=tint)
        return cls(native, f"ClipPlane.axis({axis!r}, offset={offset}, flip={flip!r})")

    @classmethod
    def plane(
        cls,
        normal: Vec3,
        offset: float = 0.0,
        *,
        section_tint: RGB | Sequence[int] | None = None,
    ) -> ClipPlane:
        """Cut the scene with an arbitrary plane keeping ``dot(unit(normal), p) >= offset``."""
        n = _vec3(normal, "normal")
        tint = _rgb(section_tint, "section_tint")
        native = NativeClipPlane.plane(n, offset=float(offset), section_tint=tint)
        return cls(native, f"ClipPlane.plane(normal={n}, offset={offset})")

    @classmethod
    def from_point_normal(
        cls,
        point: Vec3,
        normal: Vec3,
        *,
        section_tint: RGB | Sequence[int] | None = None,
    ) -> ClipPlane:
        """Cut the scene with a plane passing through ``point``, keeping the ``normal`` side."""
        pt = _vec3(point, "point")
        n = _vec3(normal, "normal")
        tint = _rgb(section_tint, "section_tint")
        native = NativeClipPlane.from_point_normal(pt, n, section_tint=tint)
        return cls(native, f"ClipPlane.from_point_normal(point={pt}, normal={n})")

    def __repr__(self) -> str:
        return self._repr


LightInput = Light | str | None


def resolve_light(light: LightInput) -> NativeLight | None:
    if light is None:
        return None
    if isinstance(light, Light):
        return light._native
    if isinstance(light, str):
        return Light.preset(light)._native
    raise TypeError(f"light must be a Light instance, preset name str, or None, got {type(light).__name__}")


def resolve_clip_plane(clip_plane: ClipPlane | None) -> NativeClipPlane | None:
    if clip_plane is None:
        return None
    if isinstance(clip_plane, ClipPlane):
        return clip_plane._native
    raise TypeError(f"clip_plane must be a ClipPlane instance or None, got {type(clip_plane).__name__}")
