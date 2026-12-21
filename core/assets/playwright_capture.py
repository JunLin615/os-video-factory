"""Capture lossless frames, then encode at the requested frame rate independent of CPU speed."""

import json
import math
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

from core.config import PlatformProfile
from core.storage import project_root
from core.tools import resolve_ffmpeg_bin


def capture_web(
    url: str,
    out: Path,
    profile: PlatformProfile,
    *,
    scroll: list[int] | None = None,
    highlight: str | None = None,
    duration: float = 5.0,
    viewport: tuple[int, int] | None = None,
) -> Path:
    if urlsplit(url).scheme not in {"https", "http", "file"}:
        raise ValueError("仅支持 http(s) 或本地 file 地址")
    width, height = viewport or (profile.width, profile.height)
    if min(width, height) < 2 or width % 2 or height % 2:
        raise ValueError("视口需为正偶数尺寸")
    if not math.isfinite(duration) or duration <= 0 or any(y < 0 for y in scroll or []):
        raise ValueError("录制时长必须为正，滚动位置不能为负")
    if out.suffix.lower() not in {".png", ".mp4"}:
        raise ValueError("采集输出需为 .png 或 .mp4")
    video = out.suffix.lower() == ".mp4"
    frames = max(1, round(duration * profile.fps)) if video else 1
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, ignore_cleanup_errors=True) as temp:
        dest = Path(temp).resolve() / out.name
        options = {
            "url": url,
            "output": str(dest),
            "width": width,
            "height": height,
            "scroll": scroll or [],
            "highlight": highlight,
            "frames": frames,
            "fps": profile.fps,
            "ffmpeg": resolve_ffmpeg_bin() if video else None,
        }
        result = subprocess.run(
            ["node", str(Path(__file__).with_name("capture.mjs"))],
            input=json.dumps(options),
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            cwd=project_root(),
            timeout=120 + frames * 3,
            check=False,
        )
        if result.returncode or not dest.is_file() or not dest.stat().st_size:
            raise RuntimeError("Playwright 采集失败 " + result.stderr[-1800:])
        dest.replace(out)
    return out
