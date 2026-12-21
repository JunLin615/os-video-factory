import asyncio
import subprocess
import sys
import wave
from types import SimpleNamespace

import imageio_ffmpeg
import pytest

from core import tools
from core.audio import (
    CosyVoiceProvider,
    EdgeTTSProvider,
    ForcedAligner,
    IndexTTSProvider,
    OpenAICompatTTSProvider,
    TTSProvider,
    create_provider,
)
from core.audio.edge import decode_mp3, parse_boundaries
from core.models import AudioTimeline
from core.storage import read_model


def event(kind="WordBoundary", text="光阑"):
    return {"type": kind, "offset": 500_000, "duration": 1_750_000, "text": text}


def test_ffmpeg_resolution_order(monkeypatch):
    monkeypatch.setattr(tools.shutil, "which", lambda name: "system")
    monkeypatch.setattr(imageio_ffmpeg, "get_ffmpeg_exe", lambda: "bundled")
    assert tools.resolve_ffmpeg_bin() == "system"
    monkeypatch.setattr(tools.shutil, "which", lambda name: None)
    monkeypatch.setattr(tools, "_bundled", lambda name: None)
    assert tools.resolve_ffmpeg_bin() == "bundled"


def test_factory_and_pronunciation(settings, script):
    edge = create_provider(script, settings)
    assert isinstance(edge, EdgeTTSProvider)
    assert edge.preprocess("铷87与光阑") == "铷八十七与光阑"
    index = create_provider(script, settings, backend="index")
    assert isinstance(index, IndexTTSProvider)
    assert index.preprocess("非球面折射率") == "(fei1 qiu2 mian4)(zhe2 she4 lv4)"
    for backend, kind in [("cosyvoice", CosyVoiceProvider), ("openai", OpenAICompatTTSProvider)]:
        assert isinstance(create_provider(script, settings, backend=backend), kind)
    with pytest.raises(ValueError):
        create_provider(script, settings, backend="missing")
    with pytest.raises(TypeError):
        ForcedAligner()
    with pytest.raises(TypeError):
        TTSProvider()


def test_native_boundaries(script):
    words, seg = parse_boundaries(
        [event(), event("SentenceBoundary")], script.segments[0], 1000, 1500
    )
    assert words[0].start_ms == 1050 and words[0].end_ms == 1225
    assert seg.sentences[0].start_ms == 1050 and seg.end_ms == 1500
    with pytest.raises(ValueError):
        parse_boundaries([], script.segments[0], 0, 100)
    with pytest.raises(ValueError):
        parse_boundaries([event()], script.segments[0], 0, 20)


def test_real_ffmpeg_roundtrip_with_mock_edge(tmp_path, settings, script, monkeypatch):
    # Real streaming MP3, including encoder padding. Pause starts at the decoded EOF.
    audio = subprocess.check_output(
        [
            tools.resolve_ffmpeg_bin(),
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=0.45",
            "-ar",
            "24000",
            "-ac",
            "1",
            "-b:a",
            "48k",
            "-f",
            "mp3",
            "pipe:1",
        ]
    )
    ms = len(decode_mp3(audio)) // 48
    calls = []

    class Fake:
        def __init__(self, text, voice, **options):
            calls.append((text, voice, options))

        async def stream(self):
            yield {"type": "audio", "data": audio[:100]}
            yield event()
            yield {"type": "audio", "data": audio[100:]}

    monkeypatch.setitem(sys.modules, "edge_tts", SimpleNamespace(Communicate=Fake))
    timeline = asyncio.run(create_provider(script, settings).synthesize(script, tmp_path))
    assert calls[0][2] == {"rate": "+7%", "pitch": "-3Hz", "boundary": "WordBoundary"}
    assert len(calls) == 2
    assert timeline.segments[1].start_ms == ms + 220 and timeline.words[1].start_ms == ms + 270
    assert ms > 225
    assert read_model(tmp_path / "timeline.json", AudioTimeline) == timeline
    with wave.open(str(tmp_path / timeline.audio_path)) as f:
        assert f.getnframes() * 1000 // f.getframerate() == timeline.duration_ms
        assert f.getnchannels() == 1 and f.getframerate() == 24000
        f.setpos(ms * 24)
        assert f.readframes(220 * 24) == bytes(220 * 48)
        assert timeline.duration_ms == ms * 2 + 220


def test_sentence_only_estimates_words(tmp_path, settings, script, monkeypatch):
    provider = create_provider(script, settings)

    async def stream(shot, boundary):
        yield {"type": "audio", "data": b"fake"}
        if boundary == "SentenceBoundary":
            yield event(boundary, shot.narration)

    monkeypatch.setattr(provider, "stream", stream)
    monkeypatch.setattr("core.audio.edge.decode_mp3", lambda b: bytes(48000))
    timeline = asyncio.run(provider.synthesize(script, tmp_path))
    assert "".join(w.text for w in timeline.words) == script.narration.replace("\n", "")
    assert timeline.words[0].start_ms == 50
    assert timeline.words[-1].end_ms == 1445
    assert timeline.segments[1].sentences[0].start_ms == 1270


def test_failed_audio_does_not_publish_metadata(tmp_path, settings, script, monkeypatch):
    provider = create_provider(script, settings)

    async def empty(shot, boundary):
        yield {"type": "audio", "data": b"no metadata"}

    monkeypatch.setattr(provider, "stream", empty)
    with pytest.raises(ValueError):
        asyncio.run(provider.synthesize(script, tmp_path))
    assert list(tmp_path.iterdir()) == []
