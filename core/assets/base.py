from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from core.config import PlatformProfile
from core.models import Shot


@dataclass(frozen=True)
class AssetBundle:
    path: Path
    kind: Literal["image", "video"]
    credit: str

    @classmethod
    def open(cls, path: Path, credit: str) -> "AssetBundle":
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f"素材缺失或为空 {path}")
        suffix = path.suffix.lower()
        if suffix in {".png", ".jpg", ".jpeg", ".webp", ".avif"}:
            return cls(path, "image", credit)
        if suffix in {".mp4", ".webm", ".mov", ".mkv"}:
            return cls(path, "video", credit)
        raise ValueError(f"不支持的素材格式 {suffix}")


@dataclass(frozen=True)
class AssetContext:
    base: Path
    output: Path
    profile: PlatformProfile
    duration_ms: int


class AssetProvider(ABC):
    @abstractmethod
    def prepare(self, shot: Shot, context: AssetContext) -> AssetBundle:
        """Materialize a local, nonempty image or video for this shot."""
