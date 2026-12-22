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


def prepare_video(source: Path, target: Path, seconds: float, fps: int) -> tuple[Path, str]:
    """Slow a modest mismatch. For longer spans, dissolve the tail into the head once.

    Keep just one seamless cycle on disk. HyperFrames resolves loop phase and rate from
    absolute composition time, including out-of-order renders and backward seeks.
    """
    duration = _seconds(source)
    rate = duration / seconds
    frames = round(duration * fps)
    if rate >= 0.72 or frames < 6:
        shutil.copyfile(source, target)
        if rate >= 1:
            return target, ""
        if rate >= 0.72:
            return target, f'data-playback-rate="{rate:.9f}"'
        return target, "loop"

    # Frame k starts the loop. The last k frames fade back to frames 0..k-1 so
    # the next sample is exactly the successor of the incoming frame at the seam.
    k = min(round(0.20 * fps), frames // 4)
    graph = (
        f"[0:v:0]setpts=PTS-STARTPTS,fps={fps},split=2[body][head];"
        f"[body]trim=start_frame={k},setpts=PTS-STARTPTS[b];"
        f"[head]trim=end_frame={k},setpts=PTS-STARTPTS[h];"
        f"[b][h]xfade=transition=fade:duration={k / fps:.9f}:offset={(frames - 2 * k) / fps:.9f},"
        "pad=ceil(iw/2)*2:ceil(ih/2)*2,format=yuv420p[v]"
    )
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
        raise RuntimeError(f"制作无缝循环片段失败 {source.name} {result.stderr[-800:]}")
    return target, "loop"
