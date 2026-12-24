import asyncio
import itertools
import json
import os
import shutil
import subprocess
import sys
import wave
from pathlib import Path

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from core import tools
from core.assets.base import AssetContext
from core.assets.playwright_capture import capture_web
from core.assets.providers import LocalBrollProvider, OsOpticsAssetProvider, prepare_assets
from core.audio import EdgeTTSProvider, create_provider
from core.audio.edge import parse_boundaries
from core.cli import app
from core.dispatch import file_digest
from core.models import AssetRequest, AudioTimeline, DispatchManifest, ReferenceCard, Shot, VideoScript
from core.quality_gate import check_script, inspect_script
from core.render import pipeline
from core.render.audio_mix import bed_args, mix_audio, mix_graph, variations, video_filter
from core.render.composer import compose, safe_insets
from core.render.graphics import diffraction_mtf, trace
from core.render.subtitles import caption_pages
from core.storage import read_model, write_json

ROOT = Path(__file__).resolve().parents[1]
DOUYIN = ROOT / "data/samples/demo_c3a_douyin.json"
BILI = ROOT / "data/samples/demo_c3b_bilibili.json"


def boundary(start=0, length=80, kind="WordBoundary", text="光阑"):
    return {"type": kind, "offset": start * 10000, "duration": length * 10000, "text": text}


@pytest.mark.parametrize("pause", [0, 220, 1500])
def test_pause_exact_pcm(settings, script, monkeypatch, tmp_path, pause):
    script.segments[0].pause_after_ms = pause
    script.segments[1].pause_after_ms = 1500
    provider = create_provider(script, settings)

    async def fake(shot):
        return b"\x01\x00" * 2400, [boundary()]

    monkeypatch.setattr(provider, "_segment", fake)
    t = asyncio.run(provider.synthesize(script, tmp_path))
    assert t.duration_ms == 200 + pause
    assert t.words[1].start_ms == 100 + pause
    with wave.open(str(tmp_path / t.audio_path)) as f:
        f.setpos(2400)
        assert f.readframes(pause * 24) == bytes(pause * 48)
        assert f.readframes(1) == b"\x01\x00"


@pytest.mark.parametrize("pause", [-1, 1501])
def test_pause_bounds(script, pause):
    with pytest.raises(ValidationError):
        Shot.model_validate({**script.segments[0].model_dump(), "pause_after_ms": pause})


def test_tail_clamp_and_corruption(script):
    shot = script.segments[0]
    for start in [99, 100, 102, 124]:
        words, _ = parse_boundaries([boundary(0, 100), boundary(start)], shot, 400, 500)
        assert [(w.start_ms, w.end_ms) for w in words] == [(400, 499), (499, 500)]
    with pytest.raises(ValueError, match="超出"):
        parse_boundaries([boundary(125)], shot, 400, 500)
    with pytest.raises(ValueError, match="重叠"):
        parse_boundaries([boundary(), boundary(10)], shot, 0, 100)


def test_fallback_weighted_order_and_native_precedence(script):
    sentence = boundary(10, 500, "SentenceBoundary", "MTF曲线，光圈1.2。")
    words, seg = parse_boundaries([sentence], script.segments[0], 100, 650)
    assert words[0].text == "MTF" and words[-1].text == "1.2。"
    assert words[0].end_ms - words[0].start_ms > words[1].end_ms - words[1].start_ms
    assert words[0].start_ms == 110 and words[-1].end_ms == 610 and len(seg.sentences) == 1
    assert all(a.end_ms == b.start_ms for a, b in itertools.pairwise(words))
    real, _ = parse_boundaries([sentence, boundary(11)], script.segments[0], 100, 650)
    assert [w.text for w in real] == ["光阑"]


def test_binary_fallbacks_and_child_env(workspace, monkeypatch):
    monkeypatch.setattr(tools.shutil, "which", lambda name: None)
    monkeypatch.setattr(tools.platform, "machine", lambda: "AMD64")
    suffix = ".exe" if os.name == "nt" else ""
    modules = workspace / "node_modules"
    ff = modules / "ffmpeg-static" / ("ffmpeg" + suffix)
    probe = modules / "ffprobe-static/bin" / sys.platform / "x64" / ("ffprobe" + suffix)
    with pytest.raises(RuntimeError, match="FFprobe"):
        tools.resolve_ffprobe_bin()
    for exe in (ff, probe):
        exe.parent.mkdir(parents=True)
        exe.write_bytes(b"test")
        exe.chmod(0o755)
    assert tools.resolve_ffmpeg_bin() == str(ff)
    assert tools.resolve_ffprobe_bin() == str(probe)
    monkeypatch.setenv("HYPERFRAMES_TELEMETRY", "1")
    env = tools.build_render_env(workspace)
    assert env["HYPERFRAMES_FFPROBE_PATH"] == str(probe)
    assert env["HYPERFRAMES_FFMPEG_PATH"] == str(ff)
    assert env["HYPERFRAMES_TELEMETRY"] == "0" and os.environ["HYPERFRAMES_TELEMETRY"] == "1"
    assert env["TMPDIR"] == str(workspace)
    monkeypatch.setattr(tools.shutil, "which", lambda name: "from-path")
    assert tools.resolve_ffprobe_bin() == "from-path"


def test_arm_probe(workspace, monkeypatch):
    monkeypatch.setattr(tools.shutil, "which", lambda name: None)
    monkeypatch.setattr(tools.platform, "machine", lambda: "aarch64")
    probe = (
        workspace
        / f"node_modules/@ffprobe-installer/{sys.platform}-arm64"
        / ("ffprobe.exe" if os.name == "nt" else "ffprobe")
    )
    probe.parent.mkdir(parents=True)
    probe.write_bytes(b"test")
    probe.chmod(0o755)
    assert tools.resolve_ffprobe_bin() == str(probe)


@pytest.mark.parametrize(
    "sample,layout,skin,duration",
    [
        (DOUYIN, "portrait", "blueprint", (25000, 30000)),
        (BILI, "landscape", "contact-sheet", (30000, 40000)),
    ],
)
def test_cli_dry_run_and_project(workspace, settings, sample, layout, skin, duration):
    script = read_model(sample, VideoScript)
    assert inspect_script(workspace, settings, script).passed
    for command in ["render", "produce"]:
        out = workspace / command
        r = CliRunner().invoke(app, [command, str(sample), "--dry-run", "--out", str(out)])
        assert r.exit_code == 0, (r.output, r.exception)
        report = json.loads(r.stdout)
        assert duration[0] <= report["duration_ms"] <= duration[1]
        assert report["dry_run"] and not (out / "final.mp4").exists()
        assert (out / "copy.txt").exists() == (command == "produce")
        html = (out / "project/composition/index.html").read_text(encoding="utf-8")
        p = settings.platforms[script.platform]
        assert f'data-width="{p.width}" data-height="{p.height}" data-fps="{p.fps}"' in html
        assert f'data-skin="{skin}"' in html and layout in html
        assert 'data-composition-id="main"' in html and 'window.__timelines["main"]' in html
        assert "gsap.timeline({paused:true})" in html and "set seconds" in html
        assert "requestAnimationFrame" not in html and "Math.random" not in html
        assert "pathLength" in html and "非相干衍射极限" in html
        assert "4 片球面光路模型" in html and "1515<i>lp/mm</i>" in html
        assert "非实测" not in html and "非实物处方" not in html
        assert (out / "project/cover/index.html").is_file()


def test_distinct_demos(settings):
    a, b = [read_model(p, VideoScript) for p in (DOUYIN, BILI)]
    assert check_script(a, [b], settings).passed and check_script(b, [a], settings).passed
    assert a.persona_id != b.persona_id and a.topic_id != b.topic_id


@pytest.mark.parametrize(
    "source,tokens,expected",
    [
        (
            "架稳相机，靶纸贴平。全开光圈，锁住曝光。",
            "架稳 相机 靶纸 贴平 全开 光圈 锁住 曝光",
            [1, 3, 5],
        ),
        ("查左、查右；对吗？对！再查左，查右。", "查左 查右 对吗 对 再 查左 查右", [0, 1, 2, 3, 5]),
        ("光圈，F1.2 全开。", "光圈， F1.2 全开。", [0]),
    ],
)
def test_caption_pauses_preserve_word_boundaries(script, source, tokens, expected):
    shot = script.segments[0]
    shot.narration = source
    events = [boundary(i * 100, text=t) for i, t in enumerate(tokens.split())]
    words, segment = parse_boundaries(events, shot, 0, 1000)
    timeline = AudioTimeline(
        script_id=script.script_id,
        audio_path="speech.wav",
        duration_ms=1000,
        words=words,
        segments=[segment],
    )
    (page,) = caption_pages(timeline, portrait=False)
    assert page["rows"] == [[[w.text, w.start_ms, w.end_ms] for w in words]]
    assert page["pause_after"] == [words[i].end_ms for i in expected]


@pytest.mark.parametrize("platform", ["douyin", "weixin_channels", "bilibili"])
def test_frame_time_words_and_safety(settings, tmp_path, platform):
    script = read_model(DOUYIN, VideoScript)
    script.platform = platform
    timeline = pipeline.estimate_timeline(script)
    p = settings.platforms[platform]
    comp = compose(script, timeline, settings, tmp_path)
    pages = caption_pages(timeline, p.aspect == "9:16")
    assert [x for page in pages for row in page["rows"] for x in row] == [
        [w.text, w.start_ms, w.end_ms] for w in timeline.words
    ]
    for page in pages:
        assert 1 <= len(page["rows"]) <= 2
        assert all(page["start"] <= a < b <= page["end"] for row in page["rows"] for _, a, b in row)
        assert all(row[-1][2] not in page["pause_after"] for row in page["rows"])
    assert all(a["end"] <= b["start"] for a, b in itertools.pairwise(pages))
    assert comp.times[0][1] == timeline.segments[1].start_ms
    assert comp.times[0][1] > timeline.segments[0].end_ms
    assert 4 <= len(pipeline.snapshot_times(comp, timeline)) <= 6
    if platform != "bilibili":
        assert safe_insets(p)["r"] >= 0.15 * p.width and safe_insets(p)["b"] >= 0.2 * p.height


def test_escaped_narration(settings, tmp_path):
    script = read_model(DOUYIN, VideoScript)
    script.segments[0].narration = "</script><script>bad()</script>"
    script.segments[0].headline = "<img onerror=bad()>"
    comp = compose(script, pipeline.estimate_timeline(script), settings, tmp_path)
    html = (comp.project / "index.html").read_text(encoding="utf-8")
    assert "<script>bad()" not in html and "&lt;img onerror" in html


def test_optics_limits():
    assert diffraction_mtf(0, 550, 1.2) == 1
    assert diffraction_mtf(1e6 / (550 * 1.2), 550, 1.2) == pytest.approx(0, abs=1e-8)
    assert diffraction_mtf(100, 450, 1.2) > diffraction_mtf(100, 650, 1.2)
    points, slope = trace(50, 0)
    assert len(points) == 9 and slope < 0
    assert [x for x, y in points] == sorted(x for x, y in points)


def test_local_assets_and_export(script, settings, tmp_path):
    shot = script.segments[0]
    shot.asset = AssetRequest(source="local.png")
    ctx = AssetContext(tmp_path, tmp_path / "assets", settings.platforms["douyin"], 1000)
    with pytest.raises(ValueError):
        LocalBrollProvider().prepare(shot, ctx)
    (tmp_path / "local.png").write_bytes(b"image")
    assert OsOpticsAssetProvider().prepare(shot, ctx).kind == "image"
    local = LocalBrollProvider()
    assert local.prepare(shot, ctx).credit == ""
    opted_in = shot.model_copy(update={"asset": AssetRequest(source="local.png", show_credit=True)})
    assert local.prepare(opted_in, ctx).credit == "B-ROLL"
    custom = shot.model_copy(update={"asset": AssetRequest(source="local.png", credit_override="来源")})
    assert local.prepare(custom, ctx).credit == "来源"
    provider = OsOpticsAssetProvider(
        [
            sys.executable,
            "-c",
            "import sys,pathlib;pathlib.Path(sys.argv[1]).write_bytes(b'chart')",
            "{output}",
        ]
    )
    assert provider.prepare(shot, ctx).path.read_bytes() == b"chart"
    timeline = pipeline.estimate_timeline(script)
    bundles = prepare_assets(script, timeline, ctx.profile, tmp_path, ctx.output)
    comp = compose(script, timeline, settings, tmp_path / "demo", bundles)
    assert (comp.project / "media-000.png").read_bytes() == b"image"
    with pytest.raises(ValueError):
        capture_web("javascript:alert(1)", tmp_path / "x.png", ctx.profile)


@pytest.mark.parametrize(
    "platform,target", [("douyin", -14), ("weixin_channels", -15), ("bilibili", -16)]
)
def test_mix_parameters(settings, platform, target, tmp_path):
    p = settings.platforms[platform]
    assert p.lufs == target
    graph = mix_graph(4, True, 0)
    assert "sidechaincompress" in graph and "amix=inputs=2" in graph and "loudnorm" in graph
    assert "aevalsrc" in bed_args(4, None, "seed")[-1]
    bgm = tmp_path / "bgm.wav"
    bgm.write_bytes(b"music")
    assert bed_args(4, bgm, "seed")[:2] == ["-stream_loop", "-1"]
    params = variations(p, "demo")
    for name, (low, high) in p.variations.model_dump().items():
        assert low <= params[name] <= high
    vf = video_filter(p, params)
    assert not vf or "crop" in vf or "brightness" in vf


def test_real_two_pass_mix(settings, tmp_path, monkeypatch):
    p = settings.platforms["douyin"].model_copy(update={"width": 180, "height": 320})
    video, voice, out = [tmp_path / f for f in ["silent.mp4", "tone.wav", "out.mp4"]]
    ff = tools.resolve_ffmpeg_bin()
    subprocess.run(
        [
            ff,
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=s=180x320:r=30:d=3",
            "-f",
            "lavfi",
            "-i",
            "sine=f=327:d=3",
            "-map",
            "0:v",
            "-c:v",
            "libx264",
            str(video),
            "-map",
            "1:a",
            str(voice),
        ],
        check=True,
    )
    if not shutil.which("ffprobe") and not tools._bundled("ffprobe"):
        monkeypatch.setattr("core.render.audio_mix.verify_media", lambda *args: {})
    for music in (None, voice):
        report = mix_audio(video, voice, out, p, 3, bgm=music)
        assert abs(report["lufs"] + 14) < 0.6 and out.stat().st_size > 1000

    # The music bed must also end at speech cutoff, even if the input is longer.
    mix_audio(video, voice, out, p, 3, bgm=voice, silence_ms=2000)
    pcm = subprocess.check_output([
        ff, "-v", "error", "-i", str(out), "-map", "0:a:0", "-ac", "1", "-ar", "48000",
        "-f", "s16le", "-",
    ])
    assert any(pcm[:96000]) and abs(len(pcm) / 96000 - 3) < .03
    assert not any(pcm[100800:])  # allow AAC's overlap window at the cut


def test_reference_is_opt_in_and_has_its_own_clock(tmp_path, settings):
    script = read_model(DOUYIN, VideoScript)
    timeline = pipeline.estimate_timeline(script)
    comp = compose(script, timeline, settings, tmp_path)
    assert comp.duration == timeline.duration_ms / 1000
    assert '<section id="reference"' not in (comp.project / "index.html").read_text(encoding="utf8")
    assert "4 片球面光路模型" in (comp.cover / "index.html").read_text(encoding="utf8")
    script.persona_id = "c2"
    for length in [1499, 3501]:
        with pytest.raises(ValidationError):
            ReferenceCard(paper_title="a", journal="b", duration_ms=length)
    for length in [1500, 2000, 3500]:
        script.reference_card = ReferenceCard(
            paper_title="A < B", journal="Journal", duration_ms=length,
        )
        card_comp = compose(script, timeline, settings, tmp_path)
        assert card_comp.times == comp.times
        assert card_comp.duration == (timeline.duration_ms + length) / 1000
        expected = (timeline.duration_ms + length / 2) / 1000
        assert pipeline.snapshot_times(card_comp, timeline)[-1] == expected
        html = (card_comp.project / "index.html").read_text(encoding="utf8")
        assert "A &lt; B" in html and 'class="doi"' not in html


@pytest.mark.parametrize("persistent", [False, True])
def test_staging_retries_after_delivery(workspace, monkeypatch, persistent):
    out = workspace / "bundle"
    remove = shutil.rmtree
    attempts, sleeps = [], []

    def locked(path, **kwargs):
        assert (out / "copy.txt").is_file()  # delivery must precede cleanup
        attempts.append(path)
        if persistent or len(attempts) == 1:
            exc = PermissionError("Chrome LevelDB is busy")
            exc.winerror = 32
            raise exc
        remove(path, **kwargs)

    monkeypatch.setattr(shutil, "rmtree", locked)
    monkeypatch.setattr(pipeline.time, "sleep", sleeps.append)
    report = pipeline.run_pipeline(DOUYIN, out, produce=True, dry_run=True)
    assert report["out"] == str(out) and (out / "project/composition/index.html").is_file()
    assert len(attempts) == (7 if persistent else 2)
    assert len(sleeps) == len(attempts) - 1 and all(0.25 <= t <= 0.5 for t in sleeps)
    assert attempts[0].exists() == persistent


def test_produce_command_contract(workspace, monkeypatch):
    async def audio(self, shot):
        return bytes(48000), [boundary(5, 800, "SentenceBoundary", shot.narration)]

    monkeypatch.setattr(EdgeTTSProvider, "_segment", audio)
    monkeypatch.setattr(pipeline, "build_render_env", lambda work: {})
    monkeypatch.setattr(pipeline, "audit_layout", lambda *args: None)
    calls = []

    def hf(args, env, **kwargs):
        calls.append(args[0])
        if args[0] == "check":
            return json.dumps({"ok": True, "layout": {"ok": True}, "runtime": {"ok": True}})
        dest = Path(args[args.index("--output") + 1])
        if args[0] == "render":
            assert Path(args[args.index("--frames-cache-dir") + 1]).parent == dest.parent
            dest.write_bytes(b"video")
        else:
            dest.mkdir()
            for idx, _ in enumerate(args[args.index("--at") + 1].split(",")):
                (dest / f"{idx}.png").write_bytes(b"png")

    def mixer(video, voice, out, *args, **kwargs):
        assert voice.is_file() and video.is_file()
        out.write_bytes(b"mixed")
        return {"lufs": -14}

    monkeypatch.setattr(pipeline, "_hf", hf)
    monkeypatch.setattr(pipeline, "mix_audio", mixer)
    out = workspace / "bundle"
    r = CliRunner().invoke(app, ["produce", str(DOUYIN), "--out", str(out)])
    assert r.exit_code == 0, (r.output, r.exception)
    assert calls == ["check", "render", "snapshot", "snapshot"]
    metrics = json.loads((out / "metrics.json").read_text("utf8"))
    assert metrics == json.loads(r.stdout)
    assert all(metrics[k] >= 0 for k in ("tts_s", "prepare_s", "hyperframes_s", "audio_mix_s"))
    assert not metrics["gpu_fallback"] and metrics["workers"] == 4
    assert {p.name for p in out.iterdir()} == {
        "final.mp4",
        "copy.txt",
        "manifest.json",
        "cover.png",
        "metrics.json",
        "preview_frames",
    }
    manifest = read_model(out / "manifest.json", DispatchManifest)
    assert manifest.sha256 == file_digest(out / "final.mp4")
    assert len(list((out / "preview_frames").glob("*.png"))) == 4


def test_gate_before_network_and_publish(workspace):
    script = read_model(DOUYIN, VideoScript)
    script.title = "家人们谁懂啊"
    path = workspace / "input.json"
    write_json(path, script.model_dump(mode="json"))
    with pytest.raises(ValueError, match="文案"):
        pipeline.run_pipeline(path, workspace / "blocked", produce=True)
    assert not (workspace / "blocked").exists()


def test_browser_seeks_and_local_capture(tmp_path, settings):
    if not (ROOT / "node_modules/playwright").is_dir() or not shutil.which("node"):
        pytest.skip("Playwright is optional in the Python-only CI job")
    if not tools.check_environment(ROOT, settings.models)["chromium"]:
        pytest.skip("Run bootstrap to install Chromium")
    source = tmp_path / "viewer.html"
    source.write_text(
        '<meta charset="utf-8"><div id="cookie-banner">Cookie</div>'
        '<h1 id="plot">RF85</h1><div style="height:2000px"></div>',
        encoding="utf-8",
    )
    profile = settings.platforms["douyin"]
    path = capture_web(source.as_uri(), tmp_path / "still.png", profile, highlight="#plot")
    png = path.read_bytes()
    assert int.from_bytes(png[16:20], "big") == profile.width
    assert int.from_bytes(png[20:24], "big") == profile.height
    clip = capture_web(
        source.as_uri(),
        tmp_path / "scroll.mp4",
        profile,
        duration=0.2,
        scroll=[0, 120],
        viewport=(180, 320),
    )
    assert clip.read_bytes()[4:8] == b"ftyp"
    script = read_model(DOUYIN, VideoScript)
    timeline = pipeline.estimate_timeline(script)
    composition = compose(script, timeline, settings, tmp_path / "demo")
    pipeline.audit_layout(composition, timeline, profile, os.environ.copy())


def test_failed_check_never_renders_or_publishes(workspace, monkeypatch):
    async def audio(self, shot):
        return bytes(48000), [boundary()]

    def failed(args, env):
        assert args[0] == "check"
        return json.dumps({"ok": False, "browserSkipped": True})

    monkeypatch.setattr(EdgeTTSProvider, "_segment", audio)
    monkeypatch.setattr(pipeline, "build_render_env", lambda work: {})
    monkeypatch.setattr(pipeline, "audit_layout", lambda *args: None)
    monkeypatch.setattr(pipeline, "_hf", failed)
    with pytest.raises(RuntimeError, match="布局"):
        pipeline.run_pipeline(DOUYIN, workspace / "broken", produce=True)
    assert not (workspace / "broken").exists()
    assert not list(workspace.glob(".osvf-*"))
