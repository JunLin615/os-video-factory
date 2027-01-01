import os
import subprocess
from itertools import pairwise
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import pytest
from PIL import ImageColor

from core.assets import c5_bench as bench
from core.assets import os_studio
from core.config import load_settings, read_yaml
from core.quality_gate.motion import audit


@pytest.mark.parametrize("name", ["optics", "mech", "render"])
def test_engine_order(tmp_path, monkeypatch, name):
    key = f"OS_{name.upper()}_BIN"
    override, on_path = tmp_path / "override", tmp_path / "in-path"
    override.touch()
    on_path.touch()
    monkeypatch.setenv(key, str(override))
    monkeypatch.setattr(os_studio, "_DEV_ROOT", tmp_path)
    monkeypatch.setattr(os_studio.shutil, "which", lambda cmd: {f"os-{name}": str(on_path)}[cmd])
    assert os_studio.engine(name) == override
    override.unlink()
    with pytest.raises(FileNotFoundError, match=key):
        os_studio.engine(name)
    monkeypatch.delenv(key)
    assert os_studio.engine(name) == on_path
    monkeypatch.setattr(os_studio.shutil, "which", lambda cmd: None)
    with pytest.raises(FileNotFoundError, match=key):
        os_studio.engine(name)
    branches = ["publish-033", "dev", "main"] if name == "render" else ["main"]
    for branch in branches:
        exe = f"Scripts/os-{name}.exe" if os.name == "nt" else f"bin/os-{name}"
        target = tmp_path / f"os-{name}" / branch / ".venv" / exe
        target.parent.mkdir(parents=True)
        target.touch()
        assert os_studio.engine(name) == target


def test_studio_projection_uses_vertical_span():
    cam = {"eye": [2, -20, 1], "target": [2, 0, 1], "span": 10}
    assert os_studio.project(cam, [3, 0, 2]) == (648, 432)
    assert os_studio.project(cam, [3, 0, 2], 720) == (432, 288)
    assert os_studio.project(cam, [2, 0, 1], (1920, 1080)) == (960, 540)
    assert os_studio.project(cam, [3, 0, 2], (1920, 1080)) == (1068, 432)
    assert os_studio.project(cam, [3, 8, 2], (1280, 720)) == (712, 288)
    cam.update(eye=[2, 0, 20], up=[0, 1, 0])
    assert os_studio.project(cam, [3, 1, 1], (1080, 1920)) == (732, 768)


@pytest.mark.parametrize(
    "w,h,expected",
    [
        (320, 180, "crop=iw*0.86:ih*0.66:iw*0.07:ih*0.14"),
        (180, 320, "crop=iw:ih*0.48:0:ih*0.24"),
    ],
)
def test_encoded_motion_crop_and_still_tail(tmp_path, w, h, expected):
    # Shot 1 moves the subject, shot 2 flashes only HUD/subtitles, shot 3 freezes.
    video = tmp_path / "subject.mkv"
    frames = np.zeros((40, h, w), dtype=np.uint8)
    top = int(h * (0.16 if w > h else 0.31))
    for i, frame in enumerate(frames):
        x = w // 4 if i % 2 else w // 2
        if i < 8 or 16 <= i < 20:
            frame[top : top + h // 16, x : x + w // 5] = 255
        if 8 <= i < 16 and i % 2:
            frame[: h // 10] = 255
            frame[-h // 8 :] = 255
            if h > w:
                frame[int(h * 0.15) : int(h * 0.22)] = 255
            else:
                frame[:, : w // 16] = 255
    subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-s",
            f"{w}x{h}",
            "-r",
            "4",
            "-pix_fmt",
            "gray",
            "-i",
            "-",
            "-c:v",
            "ffv1",
            str(video),
        ],
        input=frames.tobytes(),
        check=True,
    )
    cuts = [0, 2, 4, 10]
    results = audit(video, cuts)
    assert results == audit(video, cuts, crop=expected)
    assert [r["passed"] for r in results] == [True, False, False]
    assert results[1]["active"] == 0
    assert results[2]["active"] and results[2]["still_seconds"] > 4
    assert audit(video, cuts, crop="crop=iw:ih*0.1:0:0")[1]["passed"]


@pytest.mark.parametrize("platform", bench.PALETTES)
@pytest.mark.parametrize("panel", ["spec", "polar", "meter"])
def test_panel_continuous_rgb_frames(platform, panel):
    kw = {"size": (360, 240), "platform": platform}

    def draw(t):
        if panel == "spec":
            return bench.spec_card(
                ["Type", "CTE"], [["Steel", 16], ["Al", 23]], t, key_cell=(1, 1), **kw
            )
        if panel == "polar":
            return bench.polar_ellipse(t, phase_deg=70, temperature_c=23, **kw)
        return bench.meter_readout([0.1, 0.12, 0.108, 0.16], t, unit="%", **kw)

    frames = [draw(0.31 + i / 150) for i in range(5)]
    for frame in frames:
        assert frame.mode == "RGB" and frame.size == kw["size"]
        assert frame.getpixel((0, 0)) == ImageColor.getrgb(bench.PALETTES[platform][0])
        assert max(hi - lo for lo, hi in frame.getextrema()) > 150
    for a, b in pairwise(frames):
        # Inspect the plot itself, so a changing clock alone cannot pass.
        diff = np.any(np.asarray(a)[80:] != np.asarray(b)[80:], axis=2)
        assert 0.0001 < diff.mean() < 0.15


def test_cad_presets_and_transforms(monkeypatch, tmp_path):
    designs = {}

    def mesh(design, folder, name):
        assert folder == tmp_path
        assert design["schema"] == "os-mech/design/1" and design["units"] == "mm"
        assert design["result"] == design["features"][-1]["id"]
        designs[name] = design["features"]
        return {"vertices": [], "triangles": []}

    monkeypatch.setattr(os_studio, "mesh", mesh)
    custom = bench.metal("#abcdef")
    (tile,) = bench.breadboard_tile(tmp_path, style={"body": custom})
    assert tile["material"] == custom
    assert designs["tile"][1]["radius"] == 3 and designs["tile"][-1]["op"] == "cut"
    steel = bench.post_stack(tmp_path)
    aluminum = bench.post_stack(tmp_path, name="al", alloy="aluminum")
    assert steel[2]["material"] != aluminum[2]["material"]
    cell = bench.lens_cell(tmp_path)
    assert all(designs[obj["id"]][-1]["op"] == "cut" for obj in cell)
    assert np.allclose(
        np.array(bench.axis_x((4, 5, 6), 0.5)["matrix"]) @ [0, 0, 2, 1], [6, 5, 6, 1]
    )
    air = bench.waveplate_mount(tmp_path, section=True)
    assert "waveplate_spacer" in designs and "waveplate_cement" not in designs
    assert designs["waveplate_plate_a"][-1]["op"] == "cut"
    bonded = bench.waveplate_mount(tmp_path, "pair", bond="cemented")
    assert "pair_cement" in designs and "pair_spacer" not in designs
    dump = bench.beam_dump(tmp_path)
    assert len(designs["dump_stop"]) == 1
    objects = [tile, *steel, *aluminum, *cell, *air, *bonded, *dump]
    assert len({obj["id"] for obj in objects}) == len(objects) == len(designs)


def test_c5_settings_and_queue():
    persona = load_settings().personas["c5_a"]
    assert persona.platform_theme == {
        "douyin": "dark",
        "bilibili": "dark",
        "weixin_channels": "dark",
    }
    for platform, palette in bench.PALETTES.items():
        css = persona.platform_css[platform]
        assert tuple(css[key] for key in ("--background", "--accent", "--foreground")) == palette
    backlog = read_yaml(Path(__file__).resolve().parents[1] / "data/backlogs/c5_backlog.yaml")
    assert "30fps" in backlog["platform_division"]["bilibili"]["format"]
    assert len(backlog["topics"]) == 20
    for i, topic in enumerate(backlog["topics"], 1):
        assert topic["topic_id"].startswith(f"c5_{i:02d}_")
        if i <= 10:
            assert topic["status"] == "v2_dispatched"
        else:
            assert topic["status"] in ("v3_remake_pending", "v3_pilot_done", "v3_stage2_done", "v3_done", "v3_ready")
