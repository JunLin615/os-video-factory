import json
import sqlite3
import subprocess
from pathlib import Path
from threading import Barrier, Event

import pytest
from imageio_ffmpeg import get_ffmpeg_exe
from typer.testing import CliRunner

from core import quality_gate
from core.cli import app
from core.config import RenderOptions
from core.render import batch, pipeline
from core.render.audio_mix import variations, video_encoding
from core.render.footage import check_source_video
from core.storage import write_json

BILI = Path(__file__).resolve().parents[1] / "data/samples/demo_c3b_bilibili.json"


@pytest.mark.parametrize("fps", [30, 60])
def test_dry_run_no_ledger(workspace, monkeypatch, fps):
    def forbidden(*args, **kwargs):
        pytest.fail("dry-run touched the ledger")

    monkeypatch.setattr(sqlite3, "connect", forbidden)
    monkeypatch.setattr(quality_gate, "read_archive", forbidden)
    out = workspace / "out"
    args = ["render", str(BILI), "--dry-run", "--out", str(out), "--workers", "3"]
    if fps == 60:
        args += ["--fps", "60"]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout)
    assert report == json.loads((out / "metrics.json").read_text("utf8"))
    assert report["fps"] == fps and report["workers"] == 3
    assert f'data-fps="{fps}"' in (out / "project/composition/index.html").read_text("utf8")
    assert not (workspace / "data/archive_scripts").exists()


@pytest.mark.parametrize("step", ["check", "render"])
def test_gpu_retry(step, monkeypatch, settings, script, tmp_path, caplog):
    calls = []

    def hf(args, env, **kwargs):
        calls.append(args)
        if args[0] == step and "--browser-gpu" in args:
            raise RuntimeError("D3D11 GPU initialization failed" if step == "check"
                               else "h264_nvenc cannot load CUDA")
        return '{"ok":true,"runtime":{"ok":true},"layout":{"ok":true}}'

    monkeypatch.setattr(pipeline, "_hf", hf)
    _, silent, mode = pipeline.render_frames(
        "project", settings.platforms["douyin"], script, tmp_path, {}, RenderOptions(workers=7)
    )
    assert silent.name == "silent-cpu.mp4"
    assert mode.browser_gpu == mode.encoder_gpu == "off"
    assert "回退 CPU" in caplog.text
    assert "--browser-gpu" in calls[0]
    if step == "render":
        assert "--gpu" in calls[1]
    assert [c[0] for c in calls[-2:]] == ["check", "render"]
    assert all("--no-browser-gpu" in c and "--gpu" not in c for c in calls[-2:])
    assert calls[-1][calls[-1].index("--workers") + 1] == "7"
    assert len(calls) == (3 if step == "check" else 4)


@pytest.mark.parametrize("flags,expected", [
    ([], ("auto", "auto")), (["--browser-gpu", "--no-gpu"], ("on", "off")),
    (["--no-browser-gpu", "--gpu"], ("off", "on")),
])
def test_cli_modes(monkeypatch, tmp_path, flags, expected):
    def run(path, out, **kw):
        opts = kw["options"]
        assert (opts.browser_gpu, opts.encoder_gpu) == expected
        assert kw["no_archive"] and opts.workers == 4
        return {}

    monkeypatch.setattr("core.cli.run_pipeline", run)
    result = CliRunner().invoke(app, [
        "render", str(BILI), "--out", str(tmp_path), "--no-archive", *flags,
    ])
    assert result.exit_code == 0, result.exception


def test_copy_and_filter(settings):
    for p in settings.platforms.values():
        params = variations(p, "demo")
        assert video_encoding(p, params) == ["-c:v", "copy"]
        args = video_encoding(p, params | {"brightness": .01})
        assert "-vf" in args and "libx264" in args


def test_parallel_batch(workspace, monkeypatch, script):
    inputs = workspace / "inputs"
    out = workspace / "videos"
    sentinel = out / ".osvf-running"
    sentinel.mkdir(parents=True)
    for name in ("first", "second"):
        write_json(inputs / f"{name}.json", script.model_dump(mode="json") | {"script_id": name})
    barrier, finished, retried = Barrier(2), Event(), Event()
    dirs = set()

    def run(path, dest, **kw):
        assert kw["no_archive"]
        with pipeline.staging_dir(dest.parent, ".osvf-") as work:
            dirs.add(work)
            marker = work / "marker"
            marker.touch()
            if path.stem == "first" and not retried.is_set():
                retried.set()
                barrier.wait(timeout=5)
                raise RuntimeError("transient")
            if path.stem == "second":
                barrier.wait(timeout=5)
                assert finished.wait(5) and marker.exists()
            else:
                finished.set()
            dest.mkdir()
            (dest / "final.mp4").touch()
            (dest / "cover.png").touch()
        return {}

    monkeypatch.setattr(batch, "run_pipeline", run)
    args = ["batch-render", str(inputs), "--out-dir", str(out), "--lanes", "2", "--no-archive"]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    report = json.loads((out / "batch_render_report.json").read_text("utf8"))
    assert sorted(j["attempts"] for j in report["jobs"].values()) == [1, 2]
    assert len(dirs) == 3 and not any(p.exists() for p in dirs)
    assert list(out.glob(".osvf-*")) == [sentinel]
    monkeypatch.setattr(batch, "valid_delivery", lambda path: True)
    assert all(j["status"] == "skipped" for j in batch.batch_render([inputs], out)["jobs"].values())


@pytest.mark.parametrize("size,ratio,expected", [
    ("540x960", 9/16, ["720p"]), ("1280x720", 9/16, ["宽高比"]), ("1280x720", 16/9, []),
])
def test_source_check(tmp_path, size, ratio, expected, caplog):
    source = tmp_path / "clip.mp4"
    subprocess.run([get_ffmpeg_exe(), "-v", "error", "-f", "lavfi", "-i",
                    f"color=s={size}", "-frames:v", "1", str(source)], check=True)
    issues = check_source_video(source, ratio)
    assert len(issues) == len(expected)
    assert all(word in caplog.text for word in expected)


def test_resume_requires_decodable_cover(tmp_path, monkeypatch):
    ff = get_ffmpeg_exe()
    movie, cover = tmp_path / "final.mp4", tmp_path / "cover.png"
    subprocess.run([ff, "-v", "error", "-f", "lavfi", "-i", "color=s=64x64",
                    "-frames:v", "1", str(movie)], check=True)
    subprocess.run([ff, "-v", "error", "-i", str(movie), "-frames:v", "1", str(cover)], check=True)
    monkeypatch.setattr(batch, "resolve_ffmpeg_bin", lambda: ff)
    monkeypatch.setattr(batch, "resolve_ffprobe_bin", lambda: "probe")
    run = subprocess.run

    def probe(args, **kwargs):
        if args[0] == "probe":
            tracks = [{"codec_type": kind, "duration": "1"} for kind in ("video", "audio")]
            return subprocess.CompletedProcess(args, 0, json.dumps({"streams": tracks}))
        return run(args, **kwargs)

    monkeypatch.setattr(subprocess, "run", probe)
    assert batch.valid_delivery(tmp_path)
    cover.write_bytes(b"damaged")
    assert not batch.valid_delivery(tmp_path)


@pytest.mark.parametrize("error,opts", [
    ("layout overflow", RenderOptions()),
    ("NVENC initialization", RenderOptions(browser_gpu="on", encoder_gpu="on")),
])
def test_no_spurious_retry(monkeypatch, settings, script, tmp_path, error, opts):
    calls = []

    def fail(args, env):
        calls.append(args)
        raise RuntimeError(error)

    monkeypatch.setattr(pipeline, "_hf", fail)
    with pytest.raises(RuntimeError, match=error):
        pipeline.render_frames("project", settings.platforms["douyin"], script, tmp_path, {}, opts)
    assert len(calls) == 1
