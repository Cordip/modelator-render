"""From the repository root, use uv run --no-sync --with pillow python <path-to-this-file>."""

from io import BytesIO
from pathlib import Path

from PIL import Image, ImageChops

from modelator_render import Camera, Scene, render_blueprint


ROOT = Path(__file__).parent
scene = Scene.from_3mf(ROOT / "clamp_blender_v2.3mf")
print(scene.part_names, scene.vertex_count, "vertices,", scene.triangle_count, "triangles")
print("Bounds and size in mm", scene.bounds, scene.extents)
print("Z-fighting", scene.detect_z_fighting())


def checked_view(draw, *args, **kwargs):
    view = draw(*args, **kwargs, backface_culling=False)
    culled = draw(*args, **kwargs, backface_culling=True)
    a, b = [Image.open(BytesIO(data)).convert("RGB") for data in (view, culled)]
    print("Culling difference bounds", ImageChops.difference(a, b).getbbox())
    return view


blueprint = checked_view(
    render_blueprint,
    scene,
    panel_width=800,
    panel_height=800,
    ssaa=2,
    show_grid=True,
    color_by_part=True,
)
(ROOT / "blueprint.png").write_bytes(blueprint)

hero = Camera.look_at(
    (-148, -200, 217),
    (24, 0, 70),
    projection="orthographic",
    ortho_half_extent=89,
)
iso = checked_view(scene.render_camera, hero, width=800, height=800, ssaa=4, color_by_part=True)
(ROOT / "iso.png").write_bytes(iso)


def closeup(box_min, box_max, azimuth, elevation):
    camera = Camera.focus_box(
        box_min,
        box_max,
        azimuth_deg=azimuth,
        elevation_deg=elevation,
        projection="orthographic",
        padding=0.16,
    )
    return checked_view(
        scene.render_camera, camera, width=700, height=700, ssaa=4, color_by_part=True
    )


(ROOT / "closeup_jaw.png").write_bytes(
    closeup((-13, -12, 121), (17, 12, 134), azimuth=18, elevation=21)
)
(ROOT / "closeup_boss.png").write_bytes(
    closeup((-12, -12, 28), (12, 12, 56), azimuth=25, elevation=24)
)

pad_joint = closeup((-13, -13, 84), (13, 13, 102), azimuth=28, elevation=-16)
hub_joint = closeup((-9, -13, -2), (21, 13, 19), azimuth=55, elevation=11)
canvas = Image.new("RGB", (1400, 700))
for i, data in enumerate((pad_joint, hub_joint)):
    canvas.paste(Image.open(BytesIO(data)), (700 * i, 0))
canvas.save(ROOT / "closeup_hub.png")
