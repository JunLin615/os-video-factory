"""osvf entry point. Diagnostics go to stderr, data to stdout."""

import asyncio
import json
import subprocess
from functools import wraps
from pathlib import Path
from typing import Annotated

import typer

from core.assets.playwright_capture import capture_web
from core.audio import create_provider, enroll_voice
from core.config import DEFAULT_VC_MODEL, PLATFORMS, load_settings
from core.dispatch import (
    bundle_publish_batch,
    inspect_publish_kit,
    package_manifest,
    read_batch,
    save_batch,
    score_48h,
)
from core.llm_router import Router
from core.llm_router.reservoir import reservoir_status
from core.models import DispatchManifest, VideoScript, export_schemas
from core.quality_gate import check_script as check_sample
from core.quality_gate import check_narration_batch, inspect_script, validate_archive
from core.quality_gate.authoring import generate_script
from core.quality_gate.topics import check_facts, claim_topic, load_topics
from core.config import RenderOptions
from core.render.batch import batch_render
from core.render.pipeline import run_pipeline
from core.storage import load_environment, project_root, read_model
from core.tools import check_environment

app = typer.Typer(no_args_is_help=True, add_completion=False, pretty_exceptions_enable=False)


def emit(value: object) -> None:
    typer.echo(json.dumps(value, ensure_ascii=False, indent=2, default=str))


def command(func):
    @wraps(func)
    def run(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except (ValueError, RuntimeError, OSError, ImportError, subprocess.SubprocessError) as exc:
            typer.echo(str(exc), err=True)
            raise typer.Exit(1) from None

    return app.command(name=func.__name__.removesuffix("_cmd").replace("_", "-"))(run)


@app.command(
    context_settings={"allow_extra_args": True, "ignore_unknown_options": True},
    add_help_option=False,
)
def distribute(ctx: typer.Context):
    """用分发客户端选片或发送 ZIP，支持 --root、--plan、--allow-shared、--undistributed、--send。"""
    import os
    import sys

    factory = Path(__file__).resolve().parents[1]
    default = factory.parent / "opensci-delivery"
    dispatcher = Path(os.environ.get("OPENSCI_DELIVERY_DIR") or default) / "dispatch.py"
    if not dispatcher.is_file():
        typer.echo("请在工厂同级克隆 opensci-delivery 或设置 OPENSCI_DELIVERY_DIR", err=True)
        raise typer.Exit(1)
    env = os.environ.copy()
    env.setdefault("OPENSCI_FACTORY_DIR", str(factory))
    result = subprocess.run([sys.executable, "-X", "utf8", str(dispatcher), *ctx.args], env=env)
    raise typer.Exit(result.returncode)


@command
def doctor(strict: bool = False):
    """检查运行环境。密钥仅显示是否已设置，离线作业无需密钥。"""
    root = project_root()
    load_environment(root)
    status = check_environment(root, load_settings(root).models)
    emit(status)
    if strict and not all(
        status[k]
        for k in (
            "python_ok",
            "node_ok",
            "ffmpeg",
            "ffprobe",
            "playwright",
            "hyperframes",
            "chromium",
            "edge_tts",
        )
    ):
        raise typer.Exit(1)


@command
def validate():
    """离线校验配置、分类认领、事实引用、样片、近 30 天脚本和评级台账。"""
    root = project_root()
    settings = load_settings(root)
    topics = load_topics(root, settings)
    facts = check_facts(root, topics)
    scripts = validate_archive(root, settings, topics)
    # Reference samples aren't release history. Check their language and owner independently.
    samples = 0
    for path in (root / "data/samples").glob("*.json"):
        sample = read_model(path, VideoScript)
        topic = topics.get(sample.topic_id)
        if not topic or topic.claimed_by_persona != sample.persona_id:
            raise ValueError(f"样片与选题认领人不一致 {path}")
        result = check_sample(sample, [], settings)
        if not result.passed:
            raise ValueError(f"样片质检失败 {path} {result.issues}")
        samples += 1
    batches = 0
    for path in (root / "data/metrics").glob("*.json"):
        records = read_batch(path)
        if not records or any(
            r.batch_id != path.stem or r.persona_id not in settings.personas or r.decision is None
            for r in records
        ):
            raise ValueError(f"无效评级台账 {path}")
        if len({r.video_id.casefold() for r in records}) != len(records):
            raise ValueError(f"评级台账中有重复视频 {path}")
        batches += 1
    emit(
        {
            "ok": True,
            "personas": len(settings.personas),
            "platforms": len(settings.platforms),
            "topics": len(topics),
            "fact_packs": len(facts),
            "scripts": scripts,
            "samples": samples,
            "batches": batches,
        }
    )


@command
def export_schemas_cmd(out: Path | None = None):
    """导出 JSON Schema。"""
    emit(export_schemas(out or project_root() / "schemas"))


@command
def reservoir_status_cmd(as_json: Annotated[bool, typer.Option("--json")] = False):
    """统计完整、未过期且未发布的发片包。"""
    root = project_root()
    result = reservoir_status(root, load_settings(root))
    if as_json:
        emit(result)
        return
    typer.echo("IP       PLATFORM          AVAILABLE  TARGET  SHORTAGE")
    for r in sorted(result["rows"], key=lambda r: -r["shortage"]):
        typer.echo(
            "{persona_id:<8} {platform:<17} {available:>9} {target:>7} {shortage:>9}".format(**r)
        )
    for path in result["invalid"]:
        typer.echo(f"跳过无效包 {path}", err=True)


@command
def claim(topic_id: str, persona_id: str):
    """原子认领选题。"""
    root = project_root()
    emit(claim_topic(root, load_settings(root), topic_id, persona_id).model_dump(mode="json"))


@command
def check_script(path: Path, archive: bool = False):
    """执行离线双闸门。加 --archive 将合格脚本原子入库。"""
    root = project_root()
    result = inspect_script(
        root, load_settings(root), read_model(path, VideoScript), archive=archive
    )
    emit(result.to_dict())
    if not result.passed:
        raise typer.Exit(1)


@app.command("check-narration")
def check_narration(
    paths: list[Path], persona: str | None = None, step1_dir: Path | None = None
):
    """检查口播稿自然度和批内重复。目录扫描 *.txt，可指定初稿目录核对两步写稿。"""
    files = []
    try:
        for path in paths:
            drafts = sorted(path.glob("*.txt")) if path.is_dir() else [path]
            if not drafts:
                raise ValueError(f"目录中未找到 *.txt 口播稿 {path}")
            files.extend(drafts)
        report = check_narration_batch(
            list(dict.fromkeys(files)), load_settings(), persona_id=persona, step1_dir=step1_dir
        )
    except (OSError, ValueError) as exc:
        emit({"ok": False, "error": str(exc)})
        raise typer.Exit(1) from None
    emit(report)
    if not report["ok"]:
        raise typer.Exit(1)


@command
def create_script(topic_id: str, platform: str, script_id: str):
    """在线独立创作、审稿、重写并入库。"""
    if platform not in PLATFORMS:
        raise ValueError("未知平台")
    root = project_root()
    script = generate_script(
        root,
        load_settings(root),
        Router(),
        topic_id=topic_id,
        platform=platform,
        script_id=script_id,
    )
    emit(script.model_dump(mode="json"))


@command
def enroll_voice_cmd(
    audio_path: Path,
    name: Annotated[str, typer.Option("--name")],
    model: str = DEFAULT_VC_MODEL,
):
    """上传干声到百炼复刻音色，返回的 voice_id 可写入本地环境变量。"""
    emit(enroll_voice(audio_path, name, target_model=model))


@command
def tts(path: Path, out: Annotated[Path, typer.Option("--out")]):
    """质检后逐段合成语音和 timeline.json。"""
    root = project_root()
    settings = load_settings(root)
    script = read_model(path, VideoScript)
    result = inspect_script(root, settings, script)
    if not result.passed:
        emit(result.to_dict())
        raise typer.Exit(1)
    try:
        timeline = asyncio.run(create_provider(script, settings).synthesize(script, out))
    except Exception as exc:
        raise RuntimeError(f"TTS 未完成 {type(exc).__name__}: {exc}") from exc
    emit(
        {
            "audio": out / timeline.audio_path,
            "timeline": out / "timeline.json",
            "duration_ms": timeline.duration_ms,
            "words": len(timeline.words),
        }
    )


def _options(fps, browser_gpu, gpu, workers):
    modes = {None: "auto", True: "on", False: "off"}
    return RenderOptions(fps=fps, browser_gpu=modes[browser_gpu], encoder_gpu=modes[gpu],
                         workers=workers)


@command
def batch_render_cmd(
    inputs: list[Path],
    out_dir: Annotated[Path, typer.Option("--out-dir")],
    lanes: Annotated[int, typer.Option(min=1)] = 2,
    no_archive: bool = False,
    fps: int | None = None,
    browser_gpu: Annotated[bool | None, typer.Option("--browser-gpu/--no-browser-gpu")] = None,
    gpu: Annotated[bool | None, typer.Option("--gpu/--no-gpu")] = None,
    workers: Annotated[int, typer.Option(min=1)] = 4,
):
    """批量渲染脚本文件或目录，按脚本 ID 续跑。"""
    report = batch_render(inputs, out_dir, lanes, no_archive=no_archive,
                          options=_options(fps, browser_gpu, gpu, workers))
    emit(report)
    if report["failed"]:
        raise typer.Exit(1)


@command
def render(
    path: Path,
    out: Annotated[Path, typer.Option("--out")],
    bgm: Path | None = None,
    dry_run: bool = False,
    keep_project: bool = False,
    no_archive: bool = False,
    fps: int | None = None,
    browser_gpu: Annotated[bool | None, typer.Option("--browser-gpu/--no-browser-gpu")] = None,
    gpu: Annotated[bool | None, typer.Option("--gpu/--no-gpu")] = None,
    workers: Annotated[int, typer.Option(min=1)] = 4,
):
    """从脚本生成 MP4、封面和关键帧。--dry-run 只生成估时工程。"""
    emit(run_pipeline(path, out, bgm=bgm, dry_run=dry_run, keep_project=keep_project,
                      no_archive=no_archive, options=_options(fps, browser_gpu, gpu, workers)))


@command
def produce(
    path: Path,
    out: Annotated[Path, typer.Option("--out")],
    bgm: Path | None = None,
    dry_run: bool = False,
    keep_project: bool = False,
):
    """质检并生成可携带的真人发片包，不执行平台发布。"""
    emit(run_pipeline(path, out, produce=True, bgm=bgm, dry_run=dry_run, keep_project=keep_project))


@command
def capture_web_cmd(
    url: str,
    out: Annotated[Path, typer.Option("--out")],
    platform: Annotated[str, typer.Option("--platform")],
    scroll: Annotated[list[int] | None, typer.Option("--scroll")] = None,
    highlight: str | None = None,
    duration: float = 5.0,
):
    """按平台视口输出 PNG 或 MP4，可重复传 --scroll 指定纵向像素位置。"""
    if platform not in PLATFORMS:
        raise ValueError("未知平台")
    profile = load_settings().platforms[platform]
    emit(
        {
            "asset": capture_web(
                url, out, profile, scroll=scroll, highlight=highlight, duration=duration
            )
        }
    )


@command
def package(path: Path):
    """以清单所在目录解析相对成片路径，生成真人发布包。"""
    root = project_root()
    if read_model(path, DispatchManifest).persona_id not in load_settings(root).personas:
        raise ValueError("未知人设")
    emit({"package": package_manifest(path, root / "dist")})


@command
def check_publish_kit(
    paths: list[Path],
    extra_banned: Annotated[list[str] | None, typer.Option("--extra-banned")] = None,
):
    """逐条检查发布文案、出处与配套文件，输出 JSON 报告。"""
    settings = load_settings()
    results = []
    for path in paths:
        kit, issues = inspect_publish_kit(path, settings, extra_banned=extra_banned)
        results.append(
            {
                "path": str(path),
                "video_id": kit.video_id if kit else None,
                "ok": not issues,
                "issues": issues,
            }
        )
    ok = all(row["ok"] for row in results)
    emit({"ok": ok, "count": len(results), "results": results})
    if not ok:
        raise typer.Exit(1)


@command
def bundle_publish_kit(
    paths: list[Path],
    out_dir: Annotated[Path, typer.Option("--out", "--out-dir")],
    zip_path: Annotated[Path | None, typer.Option("--zip", "--zip-path")] = None,
    batch_title: Annotated[str, typer.Option("--title", "--batch-title")] = "发布配套包",
    extra_banned: Annotated[list[str] | None, typer.Option("--extra-banned")] = None,
):
    """从文件或目录递归收集 publish_kit.json，按平台、主题生成发布包。"""
    inputs = []
    for path in paths:
        files = sorted(path.rglob("publish_kit.json")) if path.is_dir() else [path]
        if not files:
            raise ValueError(f"目录中未找到 publish_kit.json {path}")
        inputs.extend(file.resolve() for file in files)
    emit(
        bundle_publish_batch(
            list(dict.fromkeys(inputs)),
            out_dir,
            settings=load_settings(),
            zip_path=zip_path,
            batch_title=batch_title,
            extra_banned=extra_banned,
        )
    )


@command
def score_48h_cmd(path: Path, save: bool = True):
    """对同批数据评级并写入 data/metrics，--no-save 只输出结果。"""
    root = project_root()
    settings = load_settings(root)
    records = score_48h(read_batch(path), settings.scoring)
    if any(r.persona_id not in settings.personas for r in records):
        raise ValueError("未知人设")
    if save:
        save_batch(records, root / "data/metrics")
    emit([r.model_dump(mode="json") for r in records])


if __name__ == "__main__":
    app()
