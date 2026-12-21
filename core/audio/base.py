"""Backend contracts, free of GPU SDKs and runtime model downloads."""

import re
from abc import ABC, abstractmethod
from collections.abc import Callable
from pathlib import Path

from core.config import Pronunciation, Voice
from core.models import AudioTimeline, VideoScript


class TTSProvider(ABC):
    def __init__(self, voice: Voice, lexicon: dict[str, Pronunciation], platform_rate: int = 0):
        self.voice = voice
        self.lexicon = lexicon
        self.platform_rate = platform_rate

    def preprocess(self, text: str) -> str:
        return replace_terms(text, self.lexicon, lambda entry, term: entry.spoken or term)

    @abstractmethod
    async def synthesize(self, script: VideoScript, out: Path) -> AudioTimeline:
        """Produce audio and a timeline with paths relative to out."""


class ForcedAligner(ABC):
    @abstractmethod
    async def align(self, audio: Path, script: VideoScript) -> AudioTimeline:
        """Attach measured timings to an existing recording."""


def replace_terms(
    text: str, lexicon: dict[str, Pronunciation], convert: Callable[[Pronunciation, str], str]
) -> str:
    if not lexicon:
        return text
    pattern = "|".join(map(re.escape, sorted(lexicon, key=len, reverse=True)))
    return re.sub(pattern, lambda m: convert(lexicon[m[0]], m[0]), text)


class PluginProvider(TTSProvider):
    async def synthesize(self, script: VideoScript, out: Path) -> AudioTimeline:
        raise NotImplementedError(f"{type(self).__name__} 尚未安装对应后端")


class IndexTTSProvider(PluginProvider):
    def preprocess(self, text: str) -> str:
        return replace_terms(text, self.lexicon, lambda entry, _: f"({entry.pinyin})")


class CosyVoiceProvider(PluginProvider):
    """Extension point for a local CosyVoice runner."""


class OpenAICompatTTSProvider(PluginProvider):
    """Extension point for /audio/speech and a ForcedAligner."""
