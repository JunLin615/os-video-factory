"""Bounded render lanes with private staging and atomic progress reports."""

import json
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from uuid import uuid4

from core.config import RenderOptions
from core.models import VideoScript
from core.render.pipeline import run_pipeline, staging_dir
from core.storage import read_model, write_json
from core.tools import resolve_ffmpeg_bin, resolve_ffprobe_bin


def valid_delivery(folder: Path) -> bool:
    movie, cover = folder / "final.mp4", folder / "cover.png"
    if not movie.is_file() or not cover.is_file():
        return False
    try:
        probe = subprocess.run(
            [resolve_ffprobe_bin(), "-v", "error", "-show_streams", "-of", "json", str(movie)],
            check=True, capture_output=True, timeout=30,
        )
        tracks = {s["codec_type"]: s for s in json.loads(probe.stdout)["streams"]}
        if not all(float(tracks[k]["duration"]) > 0 for k in ("video", "audio")):
            return False
        for path in (movie, cover):
            subprocess.run(
                [resolve_ffmpeg_bin(), "-v", "error", "-xerror", "-i", str(path),
                 "-map", "0:v:0", "-frames:v", "1", "-f", "null", "-"],
                check=True, capture_output=True, timeout=30,
            )
    except (subprocess.SubprocessError, ValueError, KeyError):
        return False
    return True


def _job(path, target, options, no_archive):
    if valid_delivery(target):
        return {"status": "skipped", "attempts": 0}
    if target.exists() and (not target.is_dir() or target.is_symlink() or
                            (any(target.iterdir()) and not any(
                                (target / name).is_file() for name in ("final.mp4", "cover.png")
                            ))):
        raise ValueError(f"输出位置已有其他内容 {target}")
    errors = []
    for attempt in (1, 2):
        try:
            with staging_dir(target.parent, ".osvf-batch-") as work:
                delivery = work / "result"
                metrics = run_pipeline(path, delivery, options=options, no_archive=no_archive)
                metrics["out"] = str(target)
                write_json(delivery / "metrics.json", metrics)
                if target.exists():
                    backup = target.with_name(f".incomplete-{target.name}-{uuid4().hex}")
                    target.rename(backup)
                    try:
                        delivery.rename(target)
                    except OSError:
                        backup.rename(target)
                        raise
                else:
                    delivery.rename(target)
            return {"status": "done", "attempts": attempt, "metrics": metrics, "errors": errors}
        except Exception as exc:
            errors.append(f"{type(exc).__name__}: {exc}")
    return {"status": "failed", "attempts": 2, "errors": errors}


def batch_render(inputs: list[Path], out_dir: Path, lanes: int = 2, *,
                 options: RenderOptions | None = None, no_archive: bool = False) -> dict:
    if lanes < 1:
        raise ValueError("lanes 必须大于零")
    out_dir = out_dir.resolve()
    paths = set()
    for item in inputs:
        item = item.resolve()
        if item.is_dir():
            for folder, dirs, names in item.walk():
                dirs[:] = [d for d in dirs if folder / d != out_dir and not d.startswith(".")]
                paths.update(folder / n for n in names if n.lower().endswith(".json")
                             and folder / n != out_dir / "batch_render_report.json")
        else:
            paths.add(item)
    if not paths:
        raise ValueError("未找到脚本 JSON")
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {"lanes": lanes, "jobs": {}}
    jobs = report["jobs"]
    seen = set()
    pending = {}
    for path in sorted(paths):
        try:
            name = read_model(path, VideoScript).script_id
            if name.casefold() in seen:
                raise ValueError(f"重复输出 ID {name}")
            seen.add(name.casefold())
            pending[path] = out_dir / name
        except (ValueError, OSError) as exc:
            jobs[str(path)] = {"status": "failed", "attempts": 0, "errors": [str(exc)]}
    dest = out_dir / "batch_render_report.json"
    with ThreadPoolExecutor(max_workers=lanes) as pool:
        futures = {pool.submit(_job, p, t, options, no_archive): p for p, t in pending.items()}
        for future in as_completed(futures):
            try:
                jobs[str(futures[future])] = future.result()
            except Exception as exc:
                jobs[str(futures[future])] = {"status": "failed", "errors": [str(exc)]}
            write_json(dest, report)
    report["failed"] = sum(j["status"] == "failed" for j in jobs.values())
    write_json(dest, report)
    return report
