"""Conform muted inserts to the composition clock, including offline frame seeks."""

import json
import math
import shutil
import subprocess
from pathlib import Path

from core.tools import resolve_ffmpeg_bin, resolve_ffprobe_bin


def _probe_seconds(path: Path) -> float:
    try:
        probe = resolve_ffprobe_bin()
    except RuntimeError:
        # A Python-only checkout can still dry-run local footage without npm/ffprobe.
        from imageio_ffmpeg import count_frames_and_secs

        return count_frames_and_secs(str(path))[1]
    result = subprocess.run(
        [
            probe, "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=duration:format=duration", "-of", "json", str(path),
        ],
        capture_output=True, check=True, timeout=60,
    )
    meta = json.loads(result.stdout)
    return float(meta["streams"][0].get("duration") or meta["format"]["duration"])


def _seconds(path: Path) -> float:
    try:
        duration = _probe_seconds(path)
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError("时长无效")
        return duration
    except (OSError, RuntimeError, subprocess.SubprocessError, KeyError, IndexError, ValueError) as exc:
        raise ValueError(f"无法读取视频轨时长，请检查素材 {path.name}") from exc


def cover_frame(source: Path, target: Path) -> None:
    """Seek in the original action, before any retiming, hold or loop dissolve."""
    offset = _seconds(source) * 0.45
    for seek in (offset, 0):
        result = subprocess.run(
            [resolve_ffmpeg_bin(), "-nostdin", "-v", "error", "-y", "-ss", str(seek),
             "-i", str(source), "-map", "0:v:0", "-frames:v", "1", str(target)],
            capture_output=True, timeout=120, check=False,
        )
        if not result.returncode and target.is_file() and target.stat().st_size:
            return
    raise RuntimeError(f"无法抽取封面代表帧 {source.name}")


def prepare_video(
    source: Path, target: Path, seconds: float, fps: int, *, loop: bool = False, fit: bool = False
) -> tuple[Path, str]:
    """Conform once. Bake the final frame into the clip for frame-accurate random seeks."""
    duration = _seconds(source)
    rate = duration / seconds
    if fit:
        shutil.copyfile(source, target)
        return target, f'data-playback-rate="{rate:.9f}"'
    frames = round(duration * fps)
    if rate >= 1 or (not loop and rate >= 0.65) or (loop and frames < 6):
        shutil.copyfile(source, target)
        if rate >= 1:
            return target, ""
        return target, "loop" if loop else f'data-playback-rate="{rate:.9f}"'

    if loop:
        # Dissolve the last k frames into the head, then resume from frame k.
        k = min(round(0.20 * fps), frames // 4)
        graph = (
            f"[0:v:0]setpts=PTS-STARTPTS,fps={fps},split=2[body][head];"
            f"[body]trim=start_frame={k},setpts=PTS-STARTPTS[b];"
            f"[head]trim=end_frame={k},setpts=PTS-STARTPTS[h];"
            f"[b][h]xfade=transition=fade:duration={k / fps:.9f}:offset={(frames - 2 * k) / fps:.9f},"
        )
        timing = "loop"
    else:
        hold_at = duration / 0.72
        graph = (
            f"[0:v:0]setpts=(PTS-STARTPTS)/0.72,tpad=stop_mode=clone:stop_duration={seconds},"
            f"fps={fps},trim=end_frame={math.ceil(seconds * fps)},"
        )
        timing = f'data-hold-from="{hold_at:.9f}"'
    graph += "pad=ceil(iw/2)*2:ceil(ih/2)*2,format=yuv420p[v]"
    target = target.with_suffix(".mp4")
    result = subprocess.run(
        [
            resolve_ffmpeg_bin(), "-nostdin", "-v", "error", "-y", "-i", str(source),
            "-filter_complex", graph, "-map", "[v]", "-an", "-c:v", "libx264",
            "-preset", "fast", "-crf", "16", "-movflags", "+faststart", str(target),
        ],
        capture_output=True, timeout=1800, encoding="utf-8", errors="replace", check=False,
    )
    if result.returncode or not target.is_file() or not target.stat().st_size:
        raise RuntimeError(f"适配视频时长失败 {source.name} {result.stderr[-800:]}")
    return target, timing


def check_source_video(source: Path, stage_ratio: float) -> list[str]:
    """Warn when contain-fit leaves over 25% of the stage unused."""
    import logging
    from contextlib import closing
    from imageio_ffmpeg import read_frames

    if not math.isfinite(stage_ratio) or stage_ratio <= 0:
        raise ValueError("目标舞台宽高比必须为正数")
    with closing(read_frames(str(source))) as frames:
        width, height = next(frames)["size"]
    issues = []
    if min(width, height) < 720:
        issues.append(f"源动画短边低于 720p ({width}×{height})")
    ratio = width / height
    if min(ratio / stage_ratio, stage_ratio / ratio) < .75:
        issues.append(f"宽高比严重不匹配，源 {ratio:.3f}，舞台 {stage_ratio:.3f}")
    for issue in issues:
        logging.getLogger(__name__).warning("%s %s", source, issue)
    return issues
