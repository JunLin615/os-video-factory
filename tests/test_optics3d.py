from pathlib import Path

import pytest
from pydantic import ValidationError

from core.assets import optics3d
from core.assets.base import AssetContext
from core.assets.optics import shoot
from core.models import AssetSpec, ShootSpec


def test_stage_contract():
    assert AssetSpec(source="x.png").fit_mode == "contain"
    assert AssetSpec(source="x.png", fit_mode="cover").fit_mode == "cover"
    with pytest.raises(ValidationError):
        AssetSpec(source="x.png", fit_mode="stretch")
    for args in [{}, {"input": "run", "project": "p.json"}, {"input": "run", "background": "red"},
                 {"input": "run", "camera_motion": "shell"}, {"input": "run", "take": 3},
                 {"input": "run", "hud_metrics": [{"label": "F", "value": 1, "cmd": "x"}]}]:
        with pytest.raises(ValidationError):
            ShootSpec(kind="glb_3d", **args)


@pytest.mark.parametrize("platform,mode", [("douyin", "stage"), ("bilibili", "wide"),
                                           ("weixin_channels", "stage")])
def test_glb_clock(tmp_path, monkeypatch, settings, platform, mode):
    for name in ("optical_scene.json", "optical_scene.glb"):
        (tmp_path / name).write_bytes(b"scene")
    def render(argv, **kwargs):
        assert argv[2:5] == ["glb_3d", "--mode", mode]
        assert argv[argv.index("--duration")+1] == "2.345"
        assert "--camera-motion" in argv and "--hud-metrics" in argv
        (Path(argv[argv.index("--out")+1]) / "shot.mp4").write_bytes(b"video")
        return optics3d.subprocess.CompletedProcess(argv, 0)
    monkeypatch.setattr(optics3d.subprocess, "run", render)
    spec = ShootSpec(kind="glb_3d", input=".", hud_metrics=[dict(label="焦距", value=50, unit="mm")])
    assert shoot(spec, AssetContext(tmp_path, tmp_path, settings.platforms[platform], 2345)).is_file()


def test_project_errors(tmp_path, monkeypatch):
    project = tmp_path / "project.json"
    project.write_text("{}")
    monkeypatch.setattr(optics3d.shutil, "which", lambda _: None)
    with pytest.raises(ValueError, match="OS_OPTICS_BIN"):
        optics3d.resolve_run(project, tmp_path)
    with pytest.raises(ValueError, match="optical_scene.glb"):
        optics3d.resolve_run(tmp_path, tmp_path)


def test_three_dark_palettes(settings):
    persona = settings.personas["c2"]
    for platform, colors in {
        "douyin": ["#1A1120", "#F497C0", "#FFF6FA"],
        "bilibili": ["#16182C", "#EFA2CA", "#F5F2FF"],
        "weixin_channels": ["#171316", "#E8A895", "#FAF3EF"],
    }.items():
        assert persona.platform_theme[platform] == "dark"
        assert [persona.platform_css[platform][k] for k in ("--background", "--accent", "--foreground")] == colors


def test_stage_dimensions(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "os_optics_media"))
    from shoot import dimensions
    assert dimensions("stage", None) == (1080, 1200)
    assert dimensions("wide", None) == (1920, 1080)


def test_project_and_native_cameras(tmp_path, monkeypatch):
    project = tmp_path / "project.json"
    project.write_text("{}")
    calls = []

    def run(argv, **kwargs):
        calls.append(argv)
        if argv[1] == "project":
            output = Path(argv[argv.index("--out-dir") + 1])
            output.mkdir()
            for name in ("optical_scene.glb", "optical_scene.json"):
                (output / name).write_bytes(b"scene")
        return optics3d.subprocess.CompletedProcess(argv, 0)

    monkeypatch.setenv("OS_OPTICS_BIN", "custom-optics")
    monkeypatch.setattr(optics3d.shutil, "which", lambda name: name)
    monkeypatch.setattr(optics3d.subprocess, "run", run)
    folder = optics3d.resolve_run(project, tmp_path)
    assert calls[0][:4] == ["custom-optics", "project", "run", str(project)]
    assert optics3d.resolve_run(folder, tmp_path) == folder
    assert len(calls) == 1
    optics3d.snapshots(folder, tmp_path / "out", tmp_path / "cameras.json", "#171316")
    assert calls[1][1:] == ["view", str(folder), "--snapshot", str(tmp_path / "out"),
                            "--camera-file", str(tmp_path / "cameras.json"), "--background", "#171316"]
