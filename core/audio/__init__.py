from core.audio.base import (
    CosyVoiceProvider,
    ForcedAligner,
    IndexTTSProvider,
    OpenAICompatTTSProvider,
    TTSProvider,
)
from core.audio.dashscope_vc import DashScopeVCProvider, enroll_voice
from core.audio.edge import EdgeTTSProvider
from core.config import Settings, load_settings
from core.models import VideoScript

__all__ = [
    "CosyVoiceProvider",
    "DashScopeVCProvider",
    "EdgeTTSProvider",
    "ForcedAligner",
    "IndexTTSProvider",
    "OpenAICompatTTSProvider",
    "TTSProvider",
    "create_provider",
    "enroll_voice",
]


def create_provider(
    script: VideoScript, settings: Settings | None = None, *, backend: str | None = None
) -> TTSProvider:
    settings = settings or load_settings()
    if script.persona_id not in settings.personas:
        raise ValueError(f"未知人设 {script.persona_id}")
    voice = settings.personas[script.persona_id].tts
    providers = {
        "edge": EdgeTTSProvider,
        "dashscope_vc": DashScopeVCProvider,
        "index": IndexTTSProvider,
        "cosyvoice": CosyVoiceProvider,
        "openai": OpenAICompatTTSProvider,
    }
    name = backend or voice.provider
    if name not in providers:
        raise ValueError(f"未知 TTS 后端 {name}")
    return providers[name](
        voice, settings.pronunciation, settings.platforms[script.platform].rate_pct
    )
