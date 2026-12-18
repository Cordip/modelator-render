"""Camera definitions for free-angle and engineering blueprint rendering."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from modelator_render._native import NativeCamera

Projection = Literal["perspective", "orthographic"]
ViewName = Literal["front", "back", "right", "left", "top", "bottom", "iso", "iso_back"]
Vec3Like = Sequence[float]

BLUEPRINT_VIEWS: tuple[ViewName, ...] = ("front", "right", "top")
ALL_VIEWS: tuple[ViewName, ...] = (
    "front",
    "right",
    "top",
    "back",
    "left",
    "bottom",
    "iso",
    "iso_back",
)


def _vec3(v: Vec3Like) -> tuple[float, float, float]:
    if isinstance(v, (str, bytes, bytearray)):
        raise TypeError(f"Expected 3D numeric sequence [x, y, z], got {type(v).__name__}")
    if len(v) != 3:
        raise ValueError(f"Expected 3D vector [x, y, z], got length {len(v)}")
    return (float(v[0]), float(v[1]), float(v[2]))


@dataclass(frozen=True, slots=True)
class Camera:
    """Immutable camera specification for AI agents and scripts.

    Use the classmethod constructors for ergonomic setup:
    - :meth:`Camera.preset`: Standard CAD blueprint view (``front``, ``right``, ``top``, ``iso``).
    - :meth:`Camera.look_at`: Place the camera at an exact 3D ``position`` pointing at ``target``.
    - :meth:`Camera.orbit`: Spherical coordinates around the model or a specific point.
    - :meth:`Camera.focus_box`: Frame a specific 3D bounding box (e.g., a part joint / buffer zone).
    """

    _native: NativeCamera
    description: str = ""

    @classmethod
    def preset(cls, view: ViewName | str, *, zoom: float = 1.0) -> Camera:
        """Standard orthographic engineering view in shared model scale."""
        return cls(
            _native=NativeCamera.preset(str(view), zoom=float(zoom)),
            description=f"preset({view}, zoom={zoom})",
        )

    @classmethod
    def look_at(
        cls,
        position: Vec3Like,
        target: Vec3Like | None = None,
        *,
        up: Vec3Like = (0.0, 0.0, 1.0),
        projection: Projection = "perspective",
        fov_deg: float = 45.0,
        ortho_half_extent: float | None = None,
        near: float = 0.0,
    ) -> Camera:
        """Place the camera at any 3D world ``position`` looking toward ``target``.

        If ``target`` is omitted, the camera automatically aims at the scene's AABB center.
        """
        pos = _vec3(position)
        tgt = _vec3(target) if target is not None else None
        up_v = _vec3(up)
        return cls(
            _native=NativeCamera.look_at(
                position=pos,
                target=tgt,
                up=up_v,
                projection=projection,
                fov_deg=float(fov_deg),
                ortho_half_extent=None if ortho_half_extent is None else float(ortho_half_extent),
                near=float(near),
            ),
            description=f"look_at(pos={pos}, target={tgt}, proj={projection})",
        )

    @classmethod
    def orbit(
        cls,
        azimuth_deg: float,
        elevation_deg: float,
        *,
        target: Vec3Like | None = None,
        distance: float | None = None,
        up: Vec3Like | None = None,
        projection: Projection = "perspective",
        fov_deg: float = 45.0,
        zoom: float = 1.0,
        near: float = 0.0,
    ) -> Camera:
        """Spherical orbit camera in CAD Z-up coordinates.

        - ``azimuth_deg=0, elevation_deg=0`` -> front view (camera on ``-Y`` looking toward ``+Y``)
        - ``azimuth_deg=90, elevation_deg=0`` -> right view (camera on ``+X`` looking toward ``-X``)
        - ``azimuth_deg=0, elevation_deg=90`` -> exact top view (camera on ``+Z`` looking down)
        """
        tgt = _vec3(target) if target is not None else None
        up_v = _vec3(up) if up is not None else None
        return cls(
            _native=NativeCamera.orbit(
                azimuth_deg=float(azimuth_deg),
                elevation_deg=float(elevation_deg),
                target=tgt,
                distance=None if distance is None else float(distance),
                up=up_v,
                projection=projection,
                fov_deg=float(fov_deg),
                zoom=float(zoom),
                near=float(near),
            ),
            description=f"orbit(az={azimuth_deg}, el={elevation_deg}, proj={projection})",
        )

    @classmethod
    def focus_box(
        cls,
        box_min: Vec3Like,
        box_max: Vec3Like,
        *,
        azimuth_deg: float = 35.0,
        elevation_deg: float = 25.0,
        projection: Projection = "perspective",
        fov_deg: float = 40.0,
        padding: float = 0.35,
    ) -> Camera:
        """Aim and frame a specific 3D bounding box (ideal for inspecting a joint/seam)."""
        bmin = _vec3(box_min)
        bmax = _vec3(box_max)
        return cls(
            _native=NativeCamera.focus_box(
                box_min=bmin,
                box_max=bmax,
                azimuth_deg=float(azimuth_deg),
                elevation_deg=float(elevation_deg),
                projection=projection,
                fov_deg=float(fov_deg),
                padding=float(padding),
            ),
            description=f"focus_box({bmin}..{bmax}, az={azimuth_deg}, el={elevation_deg})",
        )
