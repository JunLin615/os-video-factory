"""Keep every incomplete job under a private staging directory on the output volume."""

import asyncio
import gc
import json
import logging
import re
import shutil
import subprocess
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import mkdtemp

from core.assets.providers import prepare_assets
from core.audio import create_provider
from core.audio.edge import split_sentence
from core.config import PlatformProfile, RenderOptions, Settings, load_settings
from core.dispatch import file_digest, release_copy
from core.models import AudioTimeline, DispatchManifest, SegmentTiming, VideoScript
from core.quality_gate import inspect_script, language_issues
from core.render.audio_mix import mix_audio
from core.render.composer import Composition, compose, safe_insets
from core.render.footage import check_source_video
from core.render.subtitles import caption_pages
from core.storage import project_root, read_model, write_json
from core.tools import build_render_env, hyperframes_command


@contextmanager
def staging_dir(parent: Path, prefix: str) -> Iterator[Path]:
    """Keep delivery atomic even when Chrome releases its Windows profile late."""
    work = Path(mkdtemp(dir=parent, prefix=prefix))
    try:
        yield work
    finally:
        # The last pass must still remove unlocked siblings of a busy LevelDB file.
        for attempt in range(7):
            try:
                shutil.rmtree(work, ignore_errors=attempt == 6)
                break
            except OSError as exc:
                if isinstance(exc, FileNotFoundError) and not work.exists():
                    break
                if not isinstance(exc, (PermissionError, FileNotFoundError)) and getattr(
                    exc, "winerror", None
                ) not in (32, 33, 145):
                    raise
                if attempt < 6:
                    gc.collect()
                    time.sleep(min(0.25 * (attempt + 1), 0.5))
        if work.exists():
            logging.getLogger(__name__).warning("临时目录仍被占用，已保留 %s", work)


def estimate_timeline(script: VideoScript) -> AudioTimeline:
    segments, words = [], []
    start = 0
    for shot in script.segments:
        segment = SegmentTiming(
            segment_id=shot.segment_id,
            text=shot.narration,
            start_ms=start,
            end_ms=start + shot.duration_ms,
        )
        segments.append(segment)
        words.extend(split_sentence(segment))
        start = segment.end_ms + shot.pause_after_ms
    return AudioTimeline(
        script_id=script.script_id,
        audio_path="dry-run-no-audio.wav",
        words=words,
        segments=segments,
        duration_ms=segments[-1].end_ms,
    )


def snapshot_times(composition: Composition, timeline: AudioTimeline) -> list[float]:
    spans = composition.times
    if len(spans) >= 4:
        count = min(6, len(spans))
        samples = [
            (a + b) // 2
            for a, b in (spans[round(i * (len(spans) - 1) / (count - 1))] for i in range(count))
        ]
    else:
        samples = [int(timeline.duration_ms * (i + 0.5) / 5) for i in range(5)]
    centers = [(w.start_ms + w.end_ms) // 2 for w in timeline.words]
    targets = [min(centers, key=lambda x: abs(x - t)) if centers else t for t in samples]
    if len(set(targets)) != len(samples):
        targets = samples
    total_ms = round(composition.duration * 1000)
    if total_ms > timeline.duration_ms:
        targets.append((timeline.duration_ms + total_ms) // 2)
    return [ms / 1000 for ms in targets]


def _hf(args: list[str], env: dict, timeout: int = 900) -> str:
    result = subprocess.run(
        hyperframes_command(args),
        env=env,
        cwd=project_root(),
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
    )
    if result.returncode:
        detail = result.stdout[-1300:] + result.stderr[-1500:]
        if args[0] == "check":
            try:
                report = json.loads(result.stdout)
                detail = (
                    "\n".join(
                        item.get("message", "")
                        for section in report.values()
                        if isinstance(section, dict)
                        for item in section.get("findings", [])
                        if item.get("severity") == "error"
                    )[:2000]
                    or detail
                )
            except ValueError:
                pass
        raise RuntimeError(f"HyperFrames {args[0]} 失败\n{detail}")
    return result.stdout


def _snapshot(project: Path, times: list[float], dest: Path, env: dict, options: RenderOptions) -> list[Path]:
    _hf(
        [
            "snapshot",
            str(project),
            "--at",
            ",".join(f"{t:.3f}" for t in times),
            "--no-end",
            "--output",
            str(dest),
            options.browser_flag,
        ],
        env,
    )
    files = sorted(dest.glob("*.png"))
    if len(files) != len(times) or any(p.stat().st_size == 0 for p in files):
        raise RuntimeError("快照数量或文件大小异常")
    return files


def audit_layout(
    composition: Composition, timeline: AudioTimeline, profile: PlatformProfile, env: dict
) -> None:
    samples = []
    for page in caption_pages(timeline, profile.aspect == "9:16"):
        for row in page["rows"]:
            for i, (word, start, end) in enumerate(row):
                samples.append(
                    {
                        "ms": start,
                        "word": word,
                        "start": start,
                        "end": end,
                        "layout": i == len(row) // 2,
                    }
                )
    job = {
        "projects": [str(p / "index.html") for p in (composition.project, composition.cover)],
        "width": profile.width,
        "height": profile.height,
        "bounds": safe_insets(profile),
        "samples": samples,
        "spans": composition.times,
        "duration": round(composition.duration * 1000),
    }
    result = subprocess.run(
        ["node", str(Path(__file__).with_name("audit.mjs"))],
        env=env,
        input=json.dumps(job),
        capture_output=True,
        timeout=180,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if result.returncode:
        raise RuntimeError(f"平台安全区或字幕校验失败 {result.stderr[-1800:]}")


def _frames_once(project, profile, script, work, env, options, suffix):
    check = json.loads(
        _hf(
            [
                "check",
                project,
                "--json",
                "--no-cache",
                options.browser_flag,
                "--safe-zone",
                "off",
                "--samples",
                str(max(9, min(90, len(script.segments) * 2))),
            ],
            env,
        )
    )
    if (
        not check.get("ok")
        or check.get("browserSkipped")
        or not check.get("runtime", {}).get("ok")
        or not check.get("layout", {}).get("ok")
    ):
        raise RuntimeError("HyperFrames 未通过运行时和布局校验 " + json.dumps(check, ensure_ascii=False)[:2400])
    silent = work / f"silent{suffix}.mp4"
    _hf(
        [
            "render",
            project,
            "--fps",
            str(profile.fps),
            "--quality",
            "high",
            "--strict",
            "--workers",
            str(options.workers),
            *(["--gpu"] if options.encoder_gpu != "off" else []),
            options.browser_flag,
            "--video-frame-format",
            "png",
            "--frames-cache-dir",
            str(work / f"frames{suffix}"),
            "--output",
            str(silent),
        ],
        env,
        timeout=14400,
    )
    return check, silent


def render_frames(project, profile, script, work, env, options):
    try:
        check, silent = _frames_once(project, profile, script, work, env, options, "")
    except RuntimeError as exc:
        modes = (options.browser_gpu, options.encoder_gpu)
        if "auto" not in modes or not re.search(
            r"nvenc|cuda|nvidia|d3d11|\bangle\b|webgl|gpu|vaapi|videotoolbox|qsv|amf\b|"
            r"(?:initializ|open|hardware).*encoder|encoder.*(?:init|device)", str(exc), re.I
        ):
            raise
        logging.getLogger(__name__).warning("GPU 初始化失败，回退 CPU 重试一次 %s", exc)
        options = options.model_copy(update={"browser_gpu": "off", "encoder_gpu": "off"})
        check, silent = _frames_once(project, profile, script, work, env, options, "-cpu")
    return check, silent, options


def _render(
    composition: Composition,
    timeline: AudioTimeline,
    script: VideoScript,
    settings: Settings,
    work: Path,
    result: Path,
    bgm: Path | None,
    options: RenderOptions,
) -> dict:
    profile = settings.platforms[script.platform]
    env = build_render_env(work)
    project = str(composition.project)
    started = time.perf_counter()
    audit_layout(composition, timeline, profile, env)
    check, silent, effective = render_frames(project, profile, script, work, env, options)
    before_mix = time.perf_counter()
    audio = work / "audio" / timeline.audio_path
    report = mix_audio(
        silent,
        audio,
        result / "final.mp4",
        profile,
        composition.duration,
        silence_ms=script.reference_card.duration_ms if script.reference_card else 0,
        bgm=bgm,
        seed=f"{script.persona_id}/{script.platform}/{script.script_id}",
    )
    after_mix = time.perf_counter()
    frames = _snapshot(
        composition.project, snapshot_times(composition, timeline), work / "stills", env, effective
    )
    previews = result / "preview_frames"
    previews.mkdir()
    for i, path in enumerate(frames, 1):
        path.replace(previews / f"{i:02d}.png")
    _snapshot(composition.cover, [1.5], work / "poster", env, effective)[0].replace(result / "cover.png")
    report.update(
        audio_mix_s=after_mix - before_mix,
        hyperframes_s=(before_mix - started) + (time.perf_counter() - after_mix),
        gpu_fallback=effective != options,
        gpu_mode={"browser": effective.browser_gpu, "encoder": effective.encoder_gpu},
    )
    report["check_warnings"] = {
        k: v["warningCount"]
        for k, v in check.items()
        if isinstance(v, dict) and v.get("warningCount")
    }
    return report


def platform_copy(script: VideoScript, settings: Settings) -> DispatchManifest:
    """Extract from author-supplied lines. Never require a model key to ship a reviewed script."""
    start = datetime.now(timezone(timedelta(hours=8))).replace(microsecond=0)
    first = script.segments[0]
    last = script.segments[-1]
    hook = (script.hook or first.headline or re.split("[。！？]", first.narration)[0]).replace(
        "\n", ""
    )
    topics = [s.headline for s in script.segments if s.headline]
    if script.platform == "bilibili":
        title = " · ".join(x for x in (script.subject, hook) if x)
        description = first.narration + ("\n" + " / ".join(topics) if topics else "")
    elif script.platform == "weixin_channels":
        title = first.headline or hook
        description = last.narration
    else:
        title = hook
        description = first.narration
    item = DispatchManifest(
        video_id=script.script_id,
        persona_id=script.persona_id,
        platform=script.platform,
        video_path="final.mp4",
        title=script.title or title,
        description=script.description or description,
        tags=script.tags or ["光学", settings.personas[script.persona_id].role],
        pinned_comment=script.pinned_comment or last.annotation or last.narration,
        publish_start=start,
        publish_end=start + timedelta(hours=24),
        fingerprint_summary=f"{script.persona_id} / {script.platform} / {len(script.segments)} 镜",
    )
    for field in (item.title, item.description, item.pinned_comment, *item.tags):
        issues = language_issues(field, settings.rules, settings.personas[script.persona_id].banned)
        if issues:
            raise ValueError(f"发布文案未通过质检 {issues}")
    return item


def run_pipeline(
    path: Path,
    out: Path,
    *,
    produce: bool = False,
    dry_run: bool = False,
    bgm: Path | None = None,
    keep_project: bool = False,
    no_archive: bool = False,
    options: RenderOptions | None = None,
) -> dict:
    started = time.perf_counter()
    options = options or RenderOptions()
    root = project_root()
    settings = load_settings(root)
    script = read_model(path, VideoScript)
    gate = inspect_script(root, settings, script, no_archive=dry_run or no_archive)
    if not gate.passed:
        raise ValueError(f"脚本未通过质检 {gate.issues}")
    manifest = platform_copy(script, settings) if produce else None
    if bgm and not bgm.is_file():
        raise ValueError(f"找不到 BGM {bgm}")
    out = out.resolve()
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError(f"输出目录已有内容，请使用新目录 {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with staging_dir(out.parent, ".osvf-") as work:
        result = work / "deliver"
        result.mkdir()
        before_tts = time.perf_counter()
        if dry_run:
            timeline = estimate_timeline(script)
        else:
            try:
                timeline = asyncio.run(
                    create_provider(script, settings).synthesize(script, work / "audio")
                )
            except Exception as exc:
                raise RuntimeError(f"TTS 未完成 {type(exc).__name__}: {exc}") from exc
        after_tts = time.perf_counter()
        profile = settings.platforms[script.platform]
        if options.fps:
            profile.fps = options.fps
        if dry_run and any(s.visual_type == "playwright" for s in script.segments):
            raise ValueError("离线干跑请先使用本地素材或纯动效分镜")
        assets = prepare_assets(script, timeline, profile, path.resolve().parent, work / "assets")
        source_warnings = []
        margins = safe_insets(profile)
        width = profile.width - margins["l"] - margins["r"]
        height = profile.height - margins["t"] - margins["b"]
        for shot in script.segments:
            asset = assets.get(shot.segment_id)
            if asset and asset.kind == "video":
                # Mirror the .scene.showcase grid in optics.css, excluding text rows.
                if profile.aspect == "9:16":
                    extra = 96 if shot.metrics or shot.indicators else 0
                    ratio = width / (height * 0.759 - 144 - extra)
                else:
                    ratio = width * 0.65 / (height * 0.712)
                for issue in check_source_video(asset.path, ratio):
                    source_warnings.append(f"{shot.segment_id} {issue}")
        composition = compose(script, timeline, settings, work / "project", assets)
        report = {
            "out": str(out),
            "source_warnings": source_warnings,
            "tts_s": 0 if dry_run else after_tts - before_tts,
            "prepare_s": (before_tts - started) + (time.perf_counter() - after_tts),
            "hyperframes_s": 0,
            "audio_mix_s": 0,
            "gpu_mode": "dry-run",
            "gpu_fallback": False,
            "workers": options.workers,
            "fps": profile.fps,
            "dry_run": dry_run,
            "duration_ms": round(composition.duration * 1000),
            "words": len(timeline.words),
            "platform": script.platform,
        }
        if dry_run:
            write_json(result / "estimated-timeline.json", timeline.model_dump(mode="json"))
            if manifest:
                (result / "copy.txt").write_text(release_copy(manifest), encoding="utf-8")
        else:
            report.update(_render(composition, timeline, script, settings, work, result, bgm, options))
            if manifest:
                # Another worker can archive a competing draft during the render.
                final_gate = inspect_script(root, settings, script, no_archive=dry_run or no_archive)
                if not final_gate.passed:
                    raise ValueError(f"分发前脚本质检失败 {final_gate.issues}")
                manifest.sha256 = file_digest(result / "final.mp4")
                manifest.fingerprint_summary += (
                    f" / {profile.width}×{profile.height} {profile.fps}fps / {report['lufs']} LUFS"
                )
                (result / "copy.txt").write_text(
                    release_copy(manifest), encoding="utf-8", newline="\n"
                )
                write_json(result / "manifest.json", manifest.model_dump(mode="json"))
        write_json(result / "metrics.json", report)
        if dry_run or keep_project:
            (work / "project").rename(result / "project")
            if not dry_run:
                (work / "audio").rename(result / "audio")
        if out.exists():
            out.rmdir()  # empty only
        result.rename(out)
        return report
