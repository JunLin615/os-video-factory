import subprocess
from collections.abc import Sequence
from pathlib import Path

from core.assets.base import AssetBundle, AssetContext, AssetProvider
from core.assets.optics import library_path, shoot
from core.assets.playwright_capture import capture_web
from core.config import PlatformProfile
from core.models import AudioTimeline, Shot, VideoScript


def _credit(shot: Shot, default: str) -> str:
    asset = shot.asset
    if asset and asset.credit_override is not None:
        return asset.credit_override
    return default if asset and asset.show_credit else ""


class LocalBrollProvider(AssetProvider):
    credit = "B-ROLL"

    def prepare(self, shot: Shot, context: AssetContext) -> AssetBundle:
        if not shot.asset or not shot.asset.source:
            raise ValueError(f"{shot.segment_id} 需要 asset.source")
        return AssetBundle.open(context.base / shot.asset.source, _credit(shot, self.credit))


class OsOpticsAssetProvider(LocalBrollProvider):
    credit = "os-optics"

    def __init__(self, export_command: Sequence[str] = ()):
        # Only trusted caller code can opt in to execution, never a JSON or LLM draft.
        if isinstance(export_command, (str, bytes)):
            raise ValueError("不允许传入命令字符串")
        self.command = tuple(export_command)

    def prepare(self, shot: Shot, context: AssetContext) -> AssetBundle:
        credit = _credit(shot, self.credit)
        if shot.asset and shot.asset.library_id:
            return AssetBundle.open(library_path(shot.asset.library_id), credit)
        if shot.asset and shot.asset.shoot:
            return AssetBundle.open(shoot(shot.asset.shoot, context), credit)
        if not self.command:
            if not shot.asset:
                raise ValueError(f"{shot.segment_id} 需要 asset.source、library_id 或 shoot")
            return super().prepare(shot, context)
        context.output.mkdir(parents=True, exist_ok=True)
        target = (context.output / f"{shot.segment_id}.png").resolve()
        argv = [arg.replace("{output}", str(target)) for arg in self.command]
        subprocess.run(argv, cwd=context.base, check=True, timeout=600)
        return AssetBundle.open(target, credit)


class ManimAssetProvider(LocalBrollProvider):
    """Accept pre-rendered Manim scenes without installing its Python dependencies."""

    credit = "MANIM"


class PlaywrightAssetProvider(AssetProvider):
    def prepare(self, shot: Shot, context: AssetContext) -> AssetBundle:
        asset = shot.asset
        if not asset or not asset.source:
            raise ValueError(f"{shot.segment_id} 需要网页地址")
        ext = ".mp4" if asset.record else ".png"
        source = asset.source
        if "://" not in source:
            source = (context.base / source).resolve(strict=True).as_uri()
        path = capture_web(
            source,
            context.output / (shot.segment_id + ext),
            context.profile,
            scroll=asset.scroll,
            highlight=asset.highlight,
            duration=context.duration_ms / 1000,
        )
        return AssetBundle.open(path, _credit(shot, "WEB CAPTURE"))


class LocalVideoGenProvider(AssetProvider):
    def prepare(self, shot: Shot, context: AssetContext) -> AssetBundle:
        raise NotImplementedError("需注册本地视频模型 Provider")


PROVIDERS: dict[str, AssetProvider] = {
    "os_optics": OsOpticsAssetProvider(),
    "manim": ManimAssetProvider(),
    "playwright": PlaywrightAssetProvider(),
    "local_broll": LocalBrollProvider(),
    "local_video_gen": LocalVideoGenProvider(),
}


def prepare_assets(
    script: VideoScript, timeline: AudioTimeline, profile: PlatformProfile, base: Path, output: Path
) -> dict[str, AssetBundle]:
    assets = {}
    for i, shot in enumerate(script.segments):
        if shot.visual_type == "hyperframes_motion":
            if shot.asset or shot.motion == "media_showcase":
                raise ValueError("外部素材需要指定 visual_type 素材提供方")
            continue
        if shot.motion not in (None, "media_showcase"):
            raise ValueError("外部素材仅支持 media_showcase")
        end = (
            timeline.segments[i + 1].start_ms
            if i + 1 < len(timeline.segments)
            else timeline.duration_ms
        )
        start = timeline.segments[i].start_ms if i else 0
        context = AssetContext(base, output, profile, end - start)
        assets[shot.segment_id] = PROVIDERS[shot.visual_type].prepare(shot, context)
    return assets
