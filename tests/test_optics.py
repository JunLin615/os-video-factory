import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from imageio_ffmpeg import count_frames_and_secs
from pydantic import ValidationError

from core import tools
from core.assets.base import AssetContext
from core.assets.providers import OsOpticsAssetProvider, prepare_assets
from core.models import AssetRequest, AssetSpec, Shot, VideoScript
from core.quality_gate.authoring import _storyboard
from core.render.composer import compose
from core.render.footage import prepare_video
from core.render.pipeline import audit_layout, estimate_timeline
from core.storage import write_json
from core.tools import resolve_ffmpeg_bin, resolve_ffprobe_bin


def optics_shot(**asset):
    return Shot(
        segment_id="glass", narration="看这片镜片。", visual_type="os_optics",
        visual_instruction="玻璃剖面", headline="镜片", emotion="自然",
        motion="media_showcase", duration_ms=4000, asset=asset,
    )


@pytest.fixture
def ctx(workspace, settings):
    return AssetContext(workspace, workspace / "out", settings.platforms["douyin"], 3578)


@pytest.mark.parametrize("ext,kind", [("png", "image"), ("mp4", "video")])
def test_library_and_source(ctx, ext, kind):
    provider = OsOpticsAssetProvider()
    key = "lens135_tall"
    shot = optics_shot(library_id=key)
    with pytest.raises(ValueError, match="未安装"):
        provider.prepare(shot, ctx)
    assert AssetSpec is AssetRequest
    folder = ctx.base / "os_optics_media/artifacts/library"
    relative = f"clips/master.{ext}"
    path = folder / relative
    path.parent.mkdir(parents=True)
    path.write_bytes(b"master")
    item = {
        "id": key, "shot": {"asset": {"source": relative}},
        "sha256": hashlib.sha256(b"master").hexdigest(),
    }
    index = folder / "catalog.json"
    write_json(index, {"assets": [item]})
    bundle = provider.prepare(shot, ctx)
    assert bundle.path == path and bundle.kind == kind and bundle.credit == "os-optics"
    assert not ctx.output.exists()
    assert provider.prepare(optics_shot(source=str(path.relative_to(ctx.base))), ctx) == bundle
    with pytest.raises(ValueError, match="没有 ID"):
        provider.prepare(optics_shot(library_id="missing"), ctx)
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="校验失败"):
        provider.prepare(shot, ctx)
    item["shot"]["asset"]["source"] = "../master.mp4"
    write_json(index, {"assets": [item]})
    with pytest.raises(ValueError, match="越界"):
        provider.prepare(shot, ctx)
    index.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="无效"):
        provider.prepare(shot, ctx)


@pytest.mark.parametrize(
    "options",
    [
        {}, {"source": "x", "library_id": "x"}, {"shoot": "shell"},
        {"shoot": {"kind": "lens", "command": "run"}},
        {"shoot": {"kind": "beam", "duration": 10}},
        {"shoot": {"kind": "lens", "sources": ["R_PORT"]}},
        {"shoot": {"kind": "beam", "section": 1}},
        {"shoot": {"kind": "beam", "sources": ["--replace"]}},
        {"shoot": {"kind": "dmd", "start": 16}},
        {"shoot": {"kind": "dmd", "still_frame": 16}},
        {"shoot": {"kind": "dmd", "mode": "square"}},
        {"shoot": {"kind": "lens", "take": 121}},
        {"shoot": {"kind": "lens", "mode": "bad"}},
        {"shoot": {"kind": "beam", "theme": "bad"}},
        {"shoot": {"kind": "lens", "start": True}},
        {"shoot": {"kind": "lens", "start": 2, "still_frame": 1}},
        {"shoot": {"kind": "lens", "section": -1}},
        {"shoot": {"kind": "lens", "still_frame": float("nan")}},
    ],
)
def test_invalid_parameters_are_rejected_in_chinese(options):
    with pytest.raises(ValidationError, match="素材须|复拍参数"):
        optics_shot(**options)


def test_only_optics_can_request_camera_or_library():
    with pytest.raises(ValueError, match="素材 ID"):
        optics_shot(library_id="../unsafe")
    with pytest.raises(ValueError, match="仅适用于"):
        Shot.model_validate({**optics_shot(library_id="glass").model_dump(), "visual_type": "manim"})
    with pytest.raises(ValueError, match="命令字符串"):
        OsOpticsAssetProvider("not an argv")


@pytest.fixture
def camera(ctx, monkeypatch):
    path = ctx.base / "os_optics_media/shoot.py"
    path.parent.mkdir()
    path.touch()
    calls = []

    def run(argv, **kw):
        assert argv[:2] == [sys.executable, str(path)] and not kw.get("shell")
        assert kw["cwd"] == path.parent
        calls.append(argv)
        folder = Path(argv[argv.index("--out") + 1])
        assert folder.parent == ctx.output
        name = argv[argv.index("--name") + 1]
        (folder / (name + (".png" if "--frame" in argv else ".mp4"))).write_bytes(b"ok")
        return subprocess.CompletedProcess(argv, 0, stderr="")

    monkeypatch.setattr(subprocess, "run", run)
    return calls


def test_shoot_on_measured_audio_clock(ctx, camera, script, settings):
    script.segments[0] = optics_shot(shoot={"kind": "lens", "theme": "dark", "section": 0})
    timeline = estimate_timeline(script)
    script.segments[0].duration_ms = 7777
    for platform, aspect in [("bilibili", "wide"), ("douyin", "tall")]:
        bundles = prepare_assets(
            script, timeline, settings.platforms[platform], ctx.base, ctx.output
        )
        assert bundles["glass"].kind == "video"
        args = camera[-1]
        assert args[2:7] == ["lens", "--mode", aspect, "--theme", "dark"]
        assert args[args.index("--section") + 1] == "0"
        assert args[args.index("--duration") + 1] == "4.22"
        assert args[args.index("--take") + 1] == "4.22"


@pytest.mark.parametrize(
    "kind,start,ms,expected",
    [
        ("dmd", 6.5, 3707, 3.707),
        ("dmd", 15, 3000, 1),
        ("dmd", 15.999, 60, 1 / 30),
        ("beam", 0, 62000, 60),
        ("lens", 0, 1, 1 / 30),
    ],
)
def test_camera_duration_bounds(ctx, camera, kind, start, ms, expected):
    shot = optics_shot(shoot={"kind": kind, "start": start})
    OsOpticsAssetProvider().prepare(shot, AssetContext(ctx.base, ctx.output, ctx.profile, ms))
    args = camera[-1]
    assert float(args[args.index("--duration") + 1]) == pytest.approx(expected)
    if kind == "dmd":
        assert start + (round(expected * 30) - 1) / 30 < 16 and "--take" not in args


def test_camera_still_and_inputs(ctx, camera):
    data = ctx.base / "工程 1.json"
    data.write_text("{}")
    provider = OsOpticsAssetProvider()
    shot = optics_shot(shoot={
        "kind": "beam", "input": data.name, "sources": ["R_PORT", "B_PORT"],
        "still_frame": 0, "take": 5, "mode": "square",
    })
    assert provider.prepare(shot, ctx).kind == "image"
    args = camera[-1]
    assert args[args.index("--input") + 1] == str(data)
    assert args[args.index("--mode") + 1] == "square"
    assert [args[i + 1] for i, a in enumerate(args) if a == "--source"] == ["R_PORT", "B_PORT"]
    assert "--frame" in args and "--duration" not in args and "--start" not in args
    for kind, value in [("lens", "--replace"), ("beam", "missing.json"), ("dmd", ".")]:
        with pytest.raises(ValueError, match="input|DMD"):
            provider.prepare(optics_shot(shoot={"kind": kind, "input": value}), ctx)
    assert len(camera) == 1


def test_no_camera_or_failed_camera(ctx, monkeypatch):
    provider = OsOpticsAssetProvider()
    shot = optics_shot(shoot={"kind": "lens"})
    with pytest.raises(ValueError, match="未安装"):
        provider.prepare(shot, ctx)
    path = ctx.base / "os_optics_media/shoot.py"
    path.parent.mkdir()
    path.touch()
    error = subprocess.CompletedProcess([], 1, stderr="剖面编号超界")
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: error)
    with pytest.raises(RuntimeError, match="复拍失败.*剖面编号超界"):
        provider.prepare(shot, ctx)


def test_optics_storyboard_preserves_text_and_restricts_origins():
    items = [optics_shot(library_id="lens135_tall"), optics_shot(shoot={"kind": "beam"})]
    items[1].segment_id = "path"
    context = {
        "facts": {"sources": []},
        "optics_library_ids": ["lens135_tall"],
        "optics_cameras": ["beam"],
    }
    transcript = "".join(s.narration for s in items)

    class Router:
        def complete(self, task, prompt):
            instruction = json.loads(prompt)["instruction"]
            for word in ("固定参照物", "两态对照", "横竖屏独立构图", "真曲面", "先局部再全景",
                         "asset.library_id", "asset.shoot"):
                assert word in instruction
            return json.dumps({"segments": [s.model_dump() for s in items]})

    assert len(_storyboard(Router(), context, transcript, []).segments) == 2
    for asset in [AssetSpec(source="local.png"), AssetSpec(library_id="wrong"),
                  AssetSpec(shoot={"kind": "beam", "input": "file.json"})]:
        items[0].asset = asset
        with pytest.raises(ValueError):
            _storyboard(Router(), context, transcript, [])


def test_video_retime_real_cycle_and_showcase(tmp_path, settings, monkeypatch):
    src = tmp_path / "original.mp4"
    subprocess.run([
        resolve_ffmpeg_bin(), "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=160x90:r=30:d=2",
        "-f", "lavfi", "-i", "sine=d=2", "-c:v", "libx264", "-c:a", "aac", str(src),
    ], check=True)
    for seconds, timing in [(1.5, ""), (2.5, 'data-playback-rate="0.800000000"')]:
        target, actual = prepare_video(src, tmp_path / "plain.mp4", seconds, 30)
        assert actual == timing and target.read_bytes() == src.read_bytes()
    script = VideoScript(script_id="test", topic_id="test", persona_id="c3_a", platform="douyin",
                         segments=[optics_shot(source=src.name)])
    timeline = estimate_timeline(script)
    profile = settings.platforms[script.platform]
    bundles = prepare_assets(script, timeline, profile, tmp_path, tmp_path)
    comp = compose(script, timeline, settings, tmp_path, bundles)
    html = (comp.project / "index.html").read_text(encoding="utf-8")
    assert 'loop muted data-volume="0"' in html and 'data-duration="4.000"' in html
    assert 'class="scene no-metrics showcase"' in html and 'class="stage media_showcase"' in html
    assert 'class="credit">os-optics' in html and "object-fit:contain" in html
    video = comp.project / "media-000.mp4"
    assert count_frames_and_secs(video) == (54, 1.8)

    def missing_probe():
        raise RuntimeError("Python-only")

    monkeypatch.setattr("core.render.footage.resolve_ffprobe_bin", missing_probe)
    fallback = prepare_video(src, tmp_path / "fallback.mp4", 2.5, 30)
    assert fallback[1] == 'data-playback-rate="0.800000000"'
    if not shutil.which("ffprobe") and not tools._bundled("ffprobe"):
        return
    streams = json.loads(subprocess.check_output([
        resolve_ffprobe_bin(), "-v", "error", "-show_streams", "-of", "json", str(video),
    ]))["streams"]
    assert len(streams) == 1 and streams[0]["codec_type"] == "video"
    assert int(streams[0]["nb_frames"]) == 54


@pytest.mark.parametrize("platform", ["douyin", "bilibili"])
def test_showcase_browser_safety_and_caption_seeks(platform, tmp_path, settings):
    if not tools.check_environment(Path(__file__).resolve().parents[1], settings.models)["chromium"]:
        pytest.skip("需要本地 Playwright 与 Chromium")
    shots = []
    for i, size in enumerate(("90x160", "160x90", "160x160")):
        image = tmp_path / f"shot{i}.png"
        subprocess.run(
            [resolve_ffmpeg_bin(), "-v", "error", "-f", "lavfi", "-i", f"color=s={size}",
             "-frames:v", "1", str(image)],
            check=True,
        )
        shot = optics_shot(source=image.name)
        shot.segment_id = f"shot{i}"
        shot.narration = "光学系统的入瞳口径，决定了这个镜头在这个位置能接收的光束。"
        if i == 2:
            shot = Shot.model_validate({
                **shot.model_dump(), "metrics": [{"label": "标称焦距", "value": 85, "unit": "mm"}]
            })
        shots.append(shot)
    script = VideoScript(
        script_id="capture", topic_id="test", persona_id="c3_a", platform=platform, segments=shots
    )
    timeline = estimate_timeline(script)
    profile = settings.platforms[platform]
    assets = prepare_assets(script, timeline, profile, tmp_path, tmp_path)
    comp = compose(script, timeline, settings, tmp_path, assets)
    audit_layout(comp, timeline, profile, os.environ.copy())
