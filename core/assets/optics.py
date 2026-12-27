"""Read the optional local shelf and photograph a scene on the audio clock."""

import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import mkdtemp

from core.assets.base import AssetContext
from core.assets.optics3d import camera_args
from core.dispatch import file_digest
from core.models import OpticsShoot
from core.storage import project_root, read_json


def catalog(root: Path) -> dict[str, dict]:
    index = root / "os_optics_media/artifacts/library/catalog.json"
    if not index.is_file():
        raise ValueError("未安装 os_optics_media 素材库，请恢复 artifacts/library/catalog.json 和母片")
    try:
        items = read_json(index)["assets"]
        entries = {item["id"]: item for item in items}
        if len(entries) != len(items) or not all(isinstance(k, str) for k in entries):
            raise ValueError("素材 ID 重复或无效")
        return entries
    except (KeyError, TypeError, ValueError, OSError) as exc:
        raise ValueError("光学素材库 catalog.json 无效，请重新建库并验收") from exc


def library_path(key: str) -> Path:
    root = project_root()
    library = (root / "os_optics_media/artifacts/library").resolve()
    item = catalog(root).get(key)
    if not item:
        raise ValueError(f"光学素材库没有 ID {key}，请用 media.py list 查询")
    try:
        source = Path(item["shot"]["asset"]["source"])
        path = (library / source).resolve()
        if source.anchor or not path.is_relative_to(library):
            raise ValueError("路径越界")
    except (KeyError, TypeError, ValueError, OSError) as exc:
        raise ValueError(f"光学素材 {key} 的库内路径无效或越界") from exc
    if not path.is_file():
        raise ValueError(f"光学素材 {key} 缺失，请恢复本地母片")
    if "sha256" in item and file_digest(path) != item["sha256"]:
        raise ValueError(f"光学素材 {key} 校验失败，请用 media.py verify 复核母片")
    return path


def _input_path(spec: OpticsShoot, base: Path, toolkit: Path) -> Path:
    source = spec.project or spec.input
    if not source or "\x00" in source or source.startswith(("//", "\\\\", "-")) or "://" in source:
        raise ValueError("shoot.input 或 shoot.project 需要本地工程路径")
    path = (base / source).resolve()
    if spec.kind == "glb_3d":
        return path
    if spec.kind == "dmd":
        # capture.mjs bundles film.js. Never let a script nominate arbitrary JS.
        if path != (toolkit / "artifacts/inputs/dmd/src").resolve() or not path.is_dir():
            raise ValueError("DMD 只允许工具包内置机位，请省略 input 或指定内置 src")
    elif path.suffix.lower() != ".json" or not path.is_file():
        raise ValueError("shoot.input 或 shoot.project 必须是存在的本地 JSON 文件")
    return path


def _project_scene(project: Path, directory: Path) -> Path:
    executable = shutil.which(os.getenv("OS_OPTICS_BIN", "").strip() or "os-optics")
    if not executable:
        raise ValueError("找不到 os-optics，请将 OS_OPTICS_BIN 设为可执行文件路径，或加入 PATH")
    run_dir = directory / "run"
    run_dir.mkdir()
    try:
        result = subprocess.run(
            [executable, "project", "run", str(project), "--out-dir", str(run_dir)],
            cwd=project.parent, capture_output=True, timeout=600, check=False,
            encoding="utf-8", errors="replace",
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError("os-optics 工程启动失败或超时，请检查 OS_OPTICS_BIN 和工程配置") from exc
    scene = run_dir / "optical_scene.json"
    if result.returncode or not scene.is_file() or not scene.stat().st_size:
        raise RuntimeError(f"os-optics 工程未生成有效的 optical_scene.json。{result.stderr[-1000:]}")
    return scene


def shoot(spec: OpticsShoot, context: AssetContext) -> Path:
    toolkit = project_root() / "os_optics_media"
    camera = toolkit / "shoot.py"
    if not camera.is_file():
        raise ValueError("未安装 os_optics_media/shoot.py，请安装本地光学工具包及其渲染依赖")
    mode = spec.mode
    if mode == "auto":
        portrait_mode = "tall" if spec.kind == "dmd" else "stage"
        mode = portrait_mode if context.profile.aspect == "9:16" else "wide"
    fps = context.profile.fps
    argv = [
        sys.executable, str(camera), spec.kind, "--mode", mode, "--theme", spec.theme,
        "--fps", str(fps),
    ]
    context.output.mkdir(parents=True, exist_ok=True)
    directory = Path(mkdtemp(prefix="optics-", dir=context.output)).resolve()
    if spec.input or spec.project:
        source = _input_path(spec, context.base, toolkit)
        if spec.kind == "glb_3d":
            argv.extend(camera_args(spec, source, directory, context.duration_ms))
        elif spec.project:
            if not 100 <= context.duration_ms <= 60000:
                raise ValueError("工程直连单镜须在 0.1–60 秒内，请按意群拆分")
            source = _project_scene(source, directory)
        if spec.kind != "glb_3d":
            argv.extend(["--input", str(source)])
    if spec.section is not None:
        argv.extend(["--section", str(spec.section)])
    for source in spec.sources:
        argv.extend(["--source", source])
    take = spec.take
    if spec.still_frame is not None:
        argv.extend(["--frame", str(spec.still_frame)])
        count, suffix = 1, ".png"
    else:
        # shoot.py rounds to frames and checks the timestamp of the last sampled frame.
        limit = 16 - spec.start if spec.kind == "dmd" else 60
        duration = max(1 / fps, min(context.duration_ms / 1000, limit))
        argv.extend(["--start", str(spec.start), "--duration", str(duration)])
        count, suffix = round(duration * fps), ".mp4"
        if spec.kind != "dmd" and take is None:
            take = min(120, max(0.1, spec.start + duration))
    if take is not None:
        argv.extend(["--take", str(take)])

    argv.extend(["--out", str(directory), "--name", "shot"])
    try:
        result = subprocess.run(
            argv, cwd=toolkit, capture_output=True, timeout=240 + 4 * count, check=False,
            encoding="utf-8", errors="replace",
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError(f"光学复拍启动失败或超时，请检查本机渲染环境（{spec.kind}）") from exc
    path = directory / ("shot" + suffix)
    if result.returncode or not path.is_file() or not path.stat().st_size:
        raise RuntimeError(
            f"光学复拍失败（{spec.kind}），请检查输入、机位、Node 和浏览器依赖。"
            f"{result.stderr[-1000:]}"
        )
    return path
