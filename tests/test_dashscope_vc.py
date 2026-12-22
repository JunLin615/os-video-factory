import asyncio
import base64
import io
import json
import wave
from functools import partial

import httpx
import pytest
from typer.testing import CliRunner

from core.audio import DashScopeVCProvider, create_provider, enroll_voice
from core.cli import app
from core.config import Voice
from core.models import AudioTimeline
from core.render.subtitles import caption_pages
from core.storage import read_model

MODEL = "qwen-audio-3.1-tts-plus"


def stereo_wav(frames: int) -> bytes:
    stream = io.BytesIO()
    with wave.open(stream, "wb") as wav:
        wav.setparams((2, 2, 48000, 0, "NONE", "not compressed"))
        wav.writeframes(b"\x00\x20\x00\x20" * frames)
    return stream.getvalue()


@pytest.mark.parametrize("suffix,mime", [("WAV", "wav"), ("mp3", "mpeg"), ("m4a", "mp4")])
def test_enroll_rest_and_cli(workspace, monkeypatch, suffix, mime):
    path = workspace / f"voice.{suffix}"
    raw = stereo_wav(480) if mime == "wav" else b"dry-take"
    path.write_bytes(raw)
    monkeypatch.delenv("DASHSCOPE_BASE_URL", raising=False)
    monkeypatch.setenv("DASHSCOPE_API_KEY", "local-test-key")
    calls = []

    def handler(req):
        calls.append(req)
        assert req.method == "POST"
        assert (
            str(req.url) == "https://dashscope.aliyuncs.com/api/v1/services/audio/tts/customization"
        )
        body = json.loads(req.content)
        assert body["model"] == "voice-enrollment"
        if body["input"]["action"] == "query_voice":
            assert body["input"]["voice_id"] == "private-id"
            return httpx.Response(200, json={"output": {"voice_id": "private-id", "status": "OK"}})
        expected_model = MODEL if len(calls) == 1 else "other-model"
        assert body == {
            "model": "voice-enrollment",
            "input": {
                "action": "create_voice",
                "target_model": expected_model,
                "prefix": "founder",
                "audio": f"data:audio/{mime};base64,{base64.b64encode(raw).decode()}",
            },
        }
        return httpx.Response(200, json={"output": {"voice_id": "private-id"}})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        monkeypatch.setattr(httpx, "post", client.post)
        result = enroll_voice(path, "founder", api_key="explicit")
        assert result["voice_id"] == "private-id" and result["target_model"] == MODEL
        cli = CliRunner().invoke(
            app, ["enroll-voice", str(path), "--name", "founder", "--model", "other-model"]
        )
    assert cli.exit_code == 0, cli.output
    assert json.loads(cli.stdout) == {**result, "target_model": "other-model"}
    assert [r.headers["Authorization"] for r in calls] == [
        "Bearer explicit",
        "Bearer explicit",
        "Bearer local-test-key",
        "Bearer local-test-key",
    ]
    assert "local-test-key" not in cli.output
    assert not (workspace / "data/voices.local.json").exists()


def test_missing_voice_or_key_is_offline(workspace, monkeypatch, script, settings):
    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    monkeypatch.delenv("FOUNDER_VOICE_ID", raising=False)
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: pytest.fail("unexpected request"))
    script.persona_id = "c0"
    provider = create_provider(script, settings)
    assert isinstance(provider, DashScopeVCProvider)
    with pytest.raises(ValueError, match="DASHSCOPE_API_KEY"):
        asyncio.run(provider.synthesize(script, workspace / "out"))
    monkeypatch.setenv("DASHSCOPE_API_KEY", "test-key")
    with pytest.raises(ValueError, match="FOUNDER_VOICE_ID"):
        asyncio.run(provider.synthesize(script, workspace / "out"))
    assert not (workspace / "out").exists()


@pytest.mark.parametrize(
    "pct,rate", [(-50, 0.5), (-15, 0.85), (0, None), (26, 1.26), (100, 2.0)]
)
def test_vc_persona_rate_only(workspace, monkeypatch, script, settings, pct, rate):
    script.persona_id = "c2"
    voice = settings.personas["c2"].tts
    assert (voice.provider, voice.voice, voice.rate_pct) == ("dashscope_vc", "env:C2_VOICE_ID", 0)
    settings.personas["c2"].tts = Voice(**{**voice.model_dump(), "rate_pct": pct})
    monkeypatch.setenv("DASHSCOPE_API_KEY", "test-key")
    monkeypatch.setenv("C2_VOICE_ID", "test-voice")
    posts = []

    def handler(req):
        posts.append(json.loads(req.content))
        data = base64.b64encode(stereo_wav(9600)).decode()
        return httpx.Response(200, json={"output": {"audio": {"data": data}}})

    monkeypatch.setattr(
        httpx, "AsyncClient", partial(httpx.AsyncClient, transport=httpx.MockTransport(handler))
    )
    asyncio.run(create_provider(script, settings).synthesize(script, workspace / "audio"))
    assert len(posts) == 2
    for body in posts:
        assert "rate" not in body["input"]
        assert body["input"]["voice"] == "test-voice"
        if rate is None:
            assert "parameters" not in body
        else:
            assert body["parameters"] == {"rate": rate}


@pytest.mark.parametrize("direct", [False, True])
def test_synthesis_captions_and_sample_clock(workspace, monkeypatch, settings, script, direct):
    script.persona_id = "c0"
    script.segments[0].narration = "铷87，试试。"
    script.segments[0].pause_after_ms = 173
    script.segments[1].narration = "RF85 F1.2，差不多。"
    script.segments[1].pause_after_ms = 1500
    if direct:
        settings.personas["c0"].tts = Voice(
            provider="dashscope_vc", voice="direct-id", model="custom-model", language="Auto"
        )
    monkeypatch.setenv("DASHSCOPE_API_KEY", "test-key")
    monkeypatch.setenv("DASHSCOPE_BASE_URL", "https://vc.test/prefix/")
    monkeypatch.delenv("FOUNDER_VOICE_ID", raising=False)
    (workspace / ".env").write_text("FOUNDER_VOICE_ID=env-id\n", encoding="utf-8")
    posts = []

    def handler(req):
        if req.method == "GET":
            assert str(req.url) == "https://download.test/take?signature=private"
            assert "Authorization" not in req.headers
            return httpx.Response(200, content=stereo_wav(14424))
        assert str(req.url) == (
            "https://vc.test/prefix/api/v1/services/audio/tts/SpeechSynthesizer"
        )
        assert req.headers["Authorization"] == "Bearer test-key"
        posts.append(json.loads(req.content))
        if len(posts) == 1:
            data = base64.b64encode(stereo_wav(9624)).decode()
            audio = {"data": ("data:audio/wav;base64," if direct else "") + data}
        else:
            audio = {"data": "", "url": "https://download.test/take?signature=private"}
        return httpx.Response(200, json={"output": {"audio": audio}})

    factory = partial(httpx.AsyncClient, transport=httpx.MockTransport(handler))
    monkeypatch.setattr(httpx, "AsyncClient", factory)
    out = workspace / "audio"
    timeline = asyncio.run(create_provider(script, settings).synthesize(script, out))
    assert posts == [
        {
            "model": "custom-model" if direct else MODEL,
            "input": {
                "text": line,
                "voice": "direct-id" if direct else "env-id",
                "language_type": "Auto" if direct else "Chinese",
            },
        }
        for line in ["铷八十七，试试。", "RF85 F1.2，差不多。"]
    ]
    # Each clip contains a fractional millisecond. Only the cumulative frame count is rounded.
    assert [(s.start_ms, s.end_ms) for s in timeline.segments] == [(0, 200), (373, 674)]
    assert timeline.duration_ms == 674
    assert timeline.words[0].start_ms == 0 and timeline.words[-1].end_ms == 674
    assert timeline.words[1].text == "87，"
    assert "RF85 F1.2，" in [w.text for w in timeline.words]
    assert caption_pages(timeline, True)[0]["pause_after"] == [timeline.words[1].end_ms]
    assert read_model(out / "timeline.json", AudioTimeline) == timeline
    with wave.open(str(out / timeline.audio_path)) as wav:
        assert wav.getparams()[:3] == (1, 2, 24000)
        assert wav.getnframes() == 674 * 24
        wav.setpos(4811)
        assert wav.readframes(1) != bytes(2)
        assert wav.readframes(173 * 24) == bytes(173 * 48)
        assert wav.readframes(1) != bytes(2)


@pytest.mark.parametrize("failure", ["missing", "invalid", "download", "no_audio"])
def test_bad_second_shot_publishes_nothing(workspace, monkeypatch, settings, script, failure):
    monkeypatch.setenv("DASHSCOPE_API_KEY", "test-key")
    monkeypatch.setenv("FOUNDER_VOICE_ID", "private-id")
    script.persona_id = "c0"
    replies = iter(
        [
            {"data": base64.b64encode(stereo_wav(4800)).decode()},
            {
                "missing": {},
                "invalid": {"data": "!!!"},
                "download": {"url": "https://download.test/?token=secret"},
                "no_audio": {"data": base64.b64encode(b"not audio").decode()},
            }[failure],
        ]
    )

    def handler(req):
        if req.method == "GET":
            return httpx.Response(403, text="token=secret")
        return httpx.Response(200, json={"output": {"audio": next(replies)}})

    monkeypatch.setattr(
        httpx, "AsyncClient", partial(httpx.AsyncClient, transport=httpx.MockTransport(handler))
    )
    out = workspace / "audio"
    with pytest.raises((ValueError, RuntimeError)) as exc:
        asyncio.run(create_provider(script, settings).synthesize(script, out))
    assert "secret" not in str(exc.value) and "private-id" not in str(exc.value)
    assert not list(out.iterdir())
