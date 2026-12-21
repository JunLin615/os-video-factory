"""Executable discovery shared by Python and the npm render scripts."""

import json
import os
import platform
import shutil
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path

from core.storage import project_root


def _bundled(name: str) -> str | None:
    modules = project_root() / "node_modules"
    binary = name + (".exe" if os.name == "nt" else "")
    machine = platform.machine().lower()
    arch = {
        "amd64": "x64",
        "x86_64": "x64",
        "aarch64": "arm64",
        "i386": "ia32",
        "i686": "ia32",
        "x86": "ia32",
    }.get(machine, machine)
    package = modules / f"{name}-static"
    for candidate in (
        package / binary,
        package / "bin" / sys.platform / arch / binary,
        modules / f"@{name}-installer" / f"{sys.platform}-{arch}" / binary,
    ):
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate.resolve())
    return None


def resolve_ffmpeg_bin() -> str:
    if system := shutil.which("ffmpeg"):
        return system
    if local := _bundled("ffmpeg"):
        return local
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError) as exc:
        raise RuntimeError("找不到 FFmpeg，请运行 bootstrap 安装 imageio-ffmpeg") from exc


def resolve_ffprobe_bin() -> str:
    if path := shutil.which("ffprobe") or _bundled("ffprobe"):
        return path
    raise RuntimeError("找不到 FFprobe，请运行 bootstrap 安装 ffprobe-static")


def build_render_env(work: Path | None = None) -> dict[str, str]:
    env = dict(
        os.environ,
        HYPERFRAMES_TELEMETRY="0",
        HYPERFRAMES_FFMPEG_PATH=resolve_ffmpeg_bin(),
        HYPERFRAMES_FFPROBE_PATH=resolve_ffprobe_bin(),
    )
    if work is not None:
        tmp = str(work.resolve())
        env.update(TMP=tmp, TEMP=tmp, TMPDIR=tmp)
        env.setdefault("HYPERFRAMES_CACHE_DIR", str(work.resolve() / "hf-cache"))
    if "HYPERFRAMES_BROWSER_PATH" not in env and shutil.which("node"):
        browser = subprocess.run(
            ["node", "-p", "require('playwright').chromium.executablePath()"],
            cwd=project_root(),
            capture_output=True,
            timeout=15,
            encoding="utf-8",
            check=False,
        )
        if browser.returncode == 0 and Path(browser.stdout.strip()).is_file():
            chrome = Path(browser.stdout.strip())
            shell = chrome
            for directory in chrome.parents:
                if directory.name.startswith("chromium-"):
                    sibling = directory.with_name(
                        directory.name.replace("chromium-", "chromium_headless_shell-", 1)
                    )
                    name = "chrome-headless-shell" + (".exe" if os.name == "nt" else "")
                    shell = next(sibling.glob(f"*/{name}"), chrome)
                    break
            env["HYPERFRAMES_BROWSER_PATH"] = str(shell)
    return env


def check_environment(root: Path, models) -> dict:
    status = {"python": sys.version.split()[0], "python_ok": sys.version_info >= (3, 12)}
    for name, resolve in (("ffmpeg", resolve_ffmpeg_bin), ("ffprobe", resolve_ffprobe_bin)):
        try:
            path = resolve()
            subprocess.run([path, "-version"], check=True, capture_output=True, timeout=10)
            status[name] = path
        except (RuntimeError, OSError, subprocess.SubprocessError):
            status[name] = None
    status.update(
        node=None,
        node_ok=False,
        hyperframes=None,
        playwright=None,
        chromium=False,
        edge_tts=find_spec("edge_tts") is not None,
    )
    if node := shutil.which("node"):
        probe = """
        const fs = require('fs');
        const result = {node: process.versions.node};
        for (const name of ['hyperframes','playwright']) {
          const dir = './node_modules/' + name;
          if (fs.existsSync(dir + '/package.json')) result[name] = require(dir + '/package.json').version;
        }
        if (result.playwright) result.chromium = fs.existsSync(require('playwright').chromium.executablePath());
        console.log(JSON.stringify(result));
        """
        try:
            data = subprocess.check_output([node, "-e", probe], cwd=root, timeout=15)
            status.update(json.loads(data))
            status["node_ok"] = tuple(map(int, status["node"].split(".")[:2])) >= (22, 19)
        except (OSError, ValueError, subprocess.SubprocessError):
            status["node_ok"] = False
    status["keys"] = {
        p.key_env: bool(os.getenv(p.key_env, "").strip()) for p in models.providers.values()
    }
    status["keys"]["DASHSCOPE_API_KEY"] = bool(os.getenv("DASHSCOPE_API_KEY", "").strip())
    return status


def hyperframes_command(args: list[str]) -> list[str]:
    root = project_root()
    package = root / "node_modules/hyperframes"
    entry = json.loads((package / "package.json").read_text(encoding="utf-8"))["bin"]
    script = package / (entry["hyperframes"] if isinstance(entry, dict) else entry)
    return ["node", str(script), *args]


def hyperframes(args: list[str]) -> int:
    return subprocess.call(hyperframes_command(args), env=build_render_env())


if __name__ == "__main__":
    if sys.argv[1:2] != ["hyperframes"]:
        raise SystemExit("expected hyperframes")
    raise SystemExit(hyperframes(sys.argv[2:]))
