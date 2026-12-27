"""Resolve a local OS Optics run and configure the shared frame-synchronous camera."""

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

from core.models import OpticsShoot


def _execute(*args: str) -> None:
    binary = shutil.which(os.getenv("OS_OPTICS_BIN", "").strip() or "os-optics")
    if not binary:
        raise ValueError("找不到 os-optics，请设置 OS_OPTICS_BIN 或加入 PATH")
    try:
        result = subprocess.run([binary, *args], capture_output=True, timeout=600,
                                encoding="utf-8", errors="replace")
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError("os-optics 启动失败或超时，请检查工程与本机环境") from exc
    if result.returncode:
        raise RuntimeError(f"os-optics 执行失败 {result.returncode}：{(result.stderr or result.stdout)[-1200:]}")


def resolve_run(source: Path, directory: Path) -> Path:
    source = source.resolve()
    if source.is_dir():
        run = source
    elif source.name in ("optical_scene.glb", "optical_scene.json"):
        run = source.parent
    elif source.is_file() and source.suffix.lower() == ".json":
        run = directory.resolve() / "run"
        _execute("project", "run", str(source), "--out-dir", str(run), "--status-contract", "execution")
    else:
        raise ValueError("需要本地工程 JSON 或已计算的 run 目录")
    for name in ("optical_scene.glb", "optical_scene.json"):
        if not (run / name).is_file() or not (run / name).stat().st_size:
            raise ValueError(f"运行目录缺少有效的 {name}，多配置工程请指定 configurations 下的具体目录")
    return run


def snapshots(run: Path, output: Path, camera_file: Path, background: str) -> None:
    if not re.fullmatch(r"#[0-9a-fA-F]{6}", background):
        raise ValueError("背景色应为 #rrggbb")
    _execute("view", str(run.resolve()), "--snapshot", str(output.resolve()),
             "--camera-file", str(camera_file.resolve()), "--background", background)


def camera_args(spec: OpticsShoot, source: Path, directory: Path, duration_ms: int) -> list[str]:
    if not 100 <= duration_ms <= 60000:
        raise ValueError("三维单镜须在 0.1–60 秒内，请按意群拆分")
    run = resolve_run(source, directory)
    return ["--input", str(run / "optical_scene.glb"),
            "--camera-motion", spec.camera_motion,
            "--background", spec.background or "#16182C",
            "--hud-metrics", json.dumps([metric.model_dump() for metric in spec.hud_metrics])]
