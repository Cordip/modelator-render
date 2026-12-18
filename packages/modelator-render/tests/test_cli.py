"""Positive, negative, and edge-case tests for the AXI `modelator-render` CLI."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import modelator_render as mr
import pytest
from modelator_render.cli import main as cli_main


def _make_sample_3mf(tmp_path: Path, *, bad_zfight: bool = False) -> Path:
    sc = mr.Scene.from_parts(mr.models.make_gear(coplanar_bore=bad_zfight))
    out = tmp_path / ("bad_gear.3mf" if bad_zfight else "gear.3mf")
    sc.save_3mf(out, verify=True)
    return out


def test_cli_home_help_and_version(
    capsys: pytest.CaptureFixture[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _make_sample_3mf(tmp_path)
    monkeypatch.chdir(tmp_path)

    # No-args content-first home view lists local .3mf files and commands.
    assert cli_main([]) == 0
    out = capsys.readouterr().out
    assert "bin:" in out
    assert "gear.3mf" in out
    assert "commands[5]{name,description}:" in out

    # --version
    assert cli_main(["--version"]) == 0
    assert "modelator-render:" in capsys.readouterr().out

    # Per-subcommand --help
    for sub in ("inspect", "blueprint", "views", "camera", "check"):
        assert cli_main([sub, "--help"]) == 0
        hout = capsys.readouterr().out
        assert f"command: modelator-render {sub}" in hout


def test_cli_inspect_blueprint_views_and_camera_modes(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    model = _make_sample_3mf(tmp_path)

    # 1. inspect + --z-fighting
    assert cli_main(["inspect", str(model), "--z-fighting", "--full"]) == 0
    out = capsys.readouterr().out
    assert "tris: 1024" in out
    assert "parts: 2" in out
    assert "z_fighting_conflicts: 0" in out

    # 2. blueprint
    sheet = tmp_path / "out" / "sheet.png"
    assert (
        cli_main(
            ["blueprint", str(model), "--out", str(sheet), "--panel-width", "128", "--panel-height", "128"]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "size_px: 256x256" in out
    assert sheet.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")

    # 3. views
    vdir = tmp_path / "views"
    assert (
        cli_main(
            [
                "views",
                str(model),
                "--out",
                str(vdir),
                "--views",
                "front,top",
                "--prefix",
                "demo_",
                "--width",
                "96",
                "--height",
                "96",
                "--grid",
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "outputs[2]{view,path,bytes}:" in out
    assert (vdir / "demo_front.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert (vdir / "demo_top.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")

    # 4. camera: all 4 modes (orbit, look-at, focus-box, preset)
    for idx, extra in enumerate(
        [
            ["--mode", "orbit", "--az", "40", "--el", "25", "--projection", "ortho"],
            ["--mode", "look-at", "--pos", "150,-150,120", "--target", "45,0,40", "--fov", "40"],
            [
                "--mode",
                "focus-box",
                "--box-min",
                "0,-20,0",
                "--box-max",
                "40,20,40",
                "--projection",
                "ortho",
            ],
            ["--mode", "preset", "--preset", "iso", "--zoom", "1.2", "--bg", "250,250,250"],
        ]
    ):
        img = tmp_path / f"cam_{idx}.png"
        assert (
            cli_main(["camera", str(model), "--out", str(img), "--width", "96", "--height", "96", *extra])
            == 0
        )
        assert img.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
        capsys.readouterr()


def test_cli_check_clean_and_z_fighting_conflict(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    clean = _make_sample_3mf(tmp_path, bad_zfight=False)
    assert cli_main(["check", str(clean)]) == 0
    assert "z_fighting: 0 conflicts found" in capsys.readouterr().out

    bad = _make_sample_3mf(tmp_path, bad_zfight=True)
    assert cli_main(["check", str(bad)]) == 0
    out = capsys.readouterr().out
    assert "z_fighting_conflicts:" in out
    assert "--mode focus-box" in out


def test_cli_negative_errors_exit_codes_and_module_invocation(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    model = _make_sample_3mf(tmp_path)

    # Unknown command -> exit 2 on stdout
    assert cli_main(["nonexistent"]) == 2
    assert "unknown command" in capsys.readouterr().out

    # Unknown flag -> exit 2 with valid flags listed inline on stdout
    assert cli_main(["inspect", str(model), "--bogus-flag"]) == 2
    out = capsys.readouterr().out
    assert "unknown flag --bogus-flag" in out
    assert "valid flags for `inspect`" in out

    # Missing required --out -> exit 2
    assert cli_main(["blueprint", str(model)]) == 2
    assert "--out" in capsys.readouterr().out

    # Missing required --pos for look-at -> exit 2
    assert cli_main(["camera", str(model), "--out", str(tmp_path / "x.png"), "--mode", "look-at"]) == 2
    assert "--pos" in capsys.readouterr().out

    # Conflicting color flags -> exit 2
    assert (
        cli_main(
            [
                "blueprint",
                str(model),
                "--out",
                str(tmp_path / "c.png"),
                "--color-by-part",
                "--no-color-by-part",
            ]
        )
        == 2
    )
    capsys.readouterr()

    # Invalid RGB channel -> exit 2
    assert cli_main(["blueprint", str(model), "--out", str(tmp_path / "c.png"), "--bg", "300,0,0"]) == 2
    assert "0..255" in capsys.readouterr().out

    # Nonexistent .3mf file -> exit 1 on stdout (clean structured error, no traceback)
    assert cli_main(["inspect", str(tmp_path / "missing.3mf")]) == 1
    out = capsys.readouterr().out
    assert "error:" in out
    assert "Traceback" not in out

    # End-to-end subprocess check via `python -m modelator_render`
    proc = subprocess.run(
        [sys.executable, "-m", "modelator_render", "inspect", str(model)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "tris: 1024" in proc.stdout
    assert proc.stderr == ""


def test_cli_light_clip_and_embedded_colors(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Verify --light, --light-world, --clip, --section-tint, and embedded_colors in CLI."""
    v1, t1 = mr.models.make_box(-20, -2, -10, 10, 0, 20)
    v2, t2 = mr.models.make_box(2, 20, -10, 10, 0, 20)
    colored_3mf = tmp_path / "colored.3mf"
    mr.Scene.from_parts(
        [
            {"id": "red_part", "vertices": v1, "triangles": t1, "color": (220, 40, 40)},
            {"id": "green_part", "vertices": v2, "triangles": t2, "color": (40, 200, 60)},
        ]
    ).save_3mf(colored_3mf)

    # inspect reports embedded_colors: true
    assert cli_main(["inspect", str(colored_3mf)]) == 0
    out = capsys.readouterr().out
    assert "embedded_colors: true" in out

    # blueprint with --clip + --section-tint + --light preset
    bp_cut = tmp_path / "bp_cut.png"
    assert (
        cli_main(
            [
                "blueprint",
                str(colored_3mf),
                "--out",
                str(bp_cut),
                "--panel-width",
                "160",
                "--panel-height",
                "160",
                "--ssaa",
                "1",
                "--clip",
                "y:0",
                "--section-tint",
                "210,100,90",
                "--light",
                "dramatic",
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert bp_cut.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")

    # camera with custom world-space light vector and arbitrary plane clip
    cam_out = tmp_path / "cam_cut.png"
    assert (
        cli_main(
            [
                "camera",
                str(colored_3mf),
                "--out",
                str(cam_out),
                "--mode",
                "orbit",
                "--width",
                "160",
                "--height",
                "160",
                "--ssaa",
                "1",
                "--light",
                "1,-1,2",
                "--light-world",
                "--clip",
                "1,0,0,-5",
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert cam_out.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")

    # Negative CLI usage checks -> exit 2
    assert cli_main(["blueprint", str(colored_3mf), "--out", str(bp_cut), "--light-world"]) == 2
    capsys.readouterr()
    assert (
        cli_main(["blueprint", str(colored_3mf), "--out", str(bp_cut), "--section-tint", "200,100,100"]) == 2
    )
    capsys.readouterr()
    assert cli_main(["blueprint", str(colored_3mf), "--out", str(bp_cut), "--clip", "bad_spec"]) == 2
    capsys.readouterr()

    # #7: Invalid --light / --clip / --fov values and NaN must exit with code 2 (usage error).
    for bad_argv in (
        ["blueprint", str(colored_3mf), "--out", str(bp_cut), "--light", "nonexistent"],
        ["blueprint", str(colored_3mf), "--out", str(bp_cut), "--light", "0,0,0"],
        ["blueprint", str(colored_3mf), "--out", str(bp_cut), "--clip", "x:nan"],
        ["blueprint", str(colored_3mf), "--out", str(bp_cut), "--clip", "0,0,0,5"],
        ["camera", str(colored_3mf), "--out", str(cam_out), "--mode", "orbit", "--fov", "200"],
    ):
        assert cli_main(bad_argv) == 2, f"Expected exit 2 for {bad_argv}"
        capsys.readouterr()

    # #3: --base-color on a multi-part UNCOLORED .3mf must override auto color_by_part.
    uncolored_3mf = tmp_path / "uncolored_multi.3mf"
    mr.Scene.from_parts(
        [
            {"id": "a", "vertices": v1, "triangles": t1},
            {"id": "b", "vertices": v2, "triangles": t2},
        ]
    ).save_3mf(uncolored_3mf)
    vdir_bc = tmp_path / "bc_views"
    assert (
        cli_main(
            [
                "views",
                str(uncolored_3mf),
                "--out",
                str(vdir_bc),
                "--views",
                "front",
                "--width",
                "96",
                "--height",
                "96",
                "--ssaa",
                "1",
                "--no-cavity",
                "--base-color",
                "20,40,220",
            ]
        )
        == 0
    )
    capsys.readouterr()
    # Both parts must be blue (not PART_PALETTE blue + terracotta).
    import struct
    import zlib

    raw_png = (vdir_bc / "front.png").read_bytes()
    pos = 8
    idat = bytearray()
    w = h = 0
    while pos < len(raw_png):
        ln = struct.unpack(">I", raw_png[pos : pos + 4])[0]
        tag = raw_png[pos + 4 : pos + 8]
        data = raw_png[pos + 8 : pos + 8 + ln]
        pos += 12 + ln
        if tag == b"IHDR":
            w, h = struct.unpack(">II", data[:8])
        elif tag == b"IDAT":
            idat.extend(data)
    raw_scan = zlib.decompress(bytes(idat))
    stride = w * 3
    # Decode row y=48 (filter 0 or 1)
    rows_rgb: list[bytes] = []
    prev = bytes(stride)
    for y in range(h):
        off = y * (stride + 1)
        ftype = raw_scan[off]
        cur = bytearray(raw_scan[off + 1 : off + 1 + stride])
        if ftype == 1:
            for i in range(3, stride):
                cur[i] = (cur[i] + cur[i - 3]) & 0xFF
        elif ftype == 2:
            for i in range(stride):
                cur[i] = (cur[i] + prev[i]) & 0xFF
        prev = bytes(cur)
        rows_rgb.append(prev)
    mid_row = rows_rgb[48]
    rr, rg, rb = mid_row[70 * 3 : 70 * 3 + 3]
    assert rb > rr + 60 and rb > rg + 40, f"Right part ignored --base-color, got {(rr, rg, rb)}"

    # #13: inspect with >20 parts reports help[3]: accurately.
    many_3mf = tmp_path / "many_parts.3mf"
    parts_25 = []
    for i in range(25):
        vx, tx = mr.models.make_box(i * 5.0, i * 5.0 + 2.0, 0, 2, 0, 2)
        parts_25.append({"id": f"part_{i:02d}", "vertices": vx, "triangles": tx})
    mr.Scene.from_parts(parts_25).save_3mf(many_3mf)
    assert cli_main(["inspect", str(many_3mf)]) == 0
    out_many = capsys.readouterr().out
    assert "help[3]:" in out_many
