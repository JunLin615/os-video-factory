import asyncio
import base64
import io
import json
import wave
from functools import partial
from unittest.mock import Mock

import httpx
import pytest
from typer.testing import CliRunner

from core.audio import DashScopeVCProvider, create_provider, enroll_voice
from core.audio import dashscope_vc as vc
from core.cli import app
from core.config import Voice
from core.models import AudioTimeline
from core.render.subtitles import caption_pages
from core.storage import read_model

MODEL = "qwen-audio-3.1-tts-plus"


def sse_response(pcm, words):
    sentence = {"type": "sentence-end", "sentence": {"words": [
        dict(text=text, begin_time=a, end_time=b) for text, a, b in words
    ]}}
    events = [{"audio": {"data": base64.b64encode(pcm).decode()}}, sentence, sentence]
    return httpx.Response(200, text="".join(
        "data:" + json.dumps({"output": event}) + "\n\n" for event in events
    ))


def test_sse_preserves_repeated_zero_and_overlapping_words():
    words = [("看", 0, 100), ("啊", 100, 100), ("啊", 100, 100),
             ("儿", 98, 101), ("呀", 103, 180), ("了", 200, 200)]
    _, actual = vc._sse(sse_response(bytes(200 * 48), words))
    assert actual == [("看", 0, 100), ("啊", 100, 101), ("啊", 101, 102),
                      ("儿", 102, 103), ("呀", 103, 180), ("了", 199, 200)]


@pytest.mark.parametrize("stream", ["为什会这样呀", "为什么呢会这样呀", "为甚么会这样呀", "完全无关", ""])
def test_sse_alignment_recovery(workspace, monkeypatch, settings, script, caplog, stream):
    script.persona_id = "c0"
    first, second = script.segments
    first.narration, first.pause_after_ms = "为什么？", 0
    second.narration = "会这样呀。"
    monkeypatch.setenv("DASHSCOPE_API_KEY", "test-key")
    monkeypatch.setenv("FOUNDER_VOICE_ID", "voice")
    provider = create_provider(script, settings)
    pcm = b"\x01\x02" * 28800
    words = [(c, 30 + i * 130, 110 + i * 130) for i, c in enumerate(stream)]
    post = Mock(return_value=sse_response(pcm, words))
    monkeypatch.setattr(httpx, "AsyncClient", partial(httpx.AsyncClient, transport=httpx.MockTransport(post)))
    valleys = Mock(wraps=vc.valley_cuts)
    estimate = Mock(wraps=vc._estimate)
    monkeypatch.setattr(vc, "valley_cuts", valleys)
    monkeypatch.setattr(vc, "_estimate", estimate)
    fallback = stream in ("完全无关", "")
    if fallback:
        with pytest.raises(ValueError):
            provider._native(script.segments, words)
    else:
        groups = provider._native(script.segments, words)
        assert ["".join(w.text for w in g) for g in groups] == ["为什么？", "会这样呀。"]
        if stream == "为什会这样呀":
            assert [(w.start_ms, w.end_ms) for g in groups for w in g] == [
                (30, 110), (160, 240), (240, 290), (290, 370), (420, 500), (550, 630), (680, 760)
            ]
    out = workspace / "audio"
    timeline = asyncio.run(provider.synthesize(script, out))
    post.assert_called_once()
    assert "".join(w.text for w in timeline.words) == "为什么？会这样呀。"
    with wave.open(str(out / timeline.audio_path)) as wav:
        assert wav.readframes(wav.getnframes()) == pcm
    if fallback:
        valleys.assert_called_once_with(pcm, ["为什么？", "会这样呀。"])
        assert estimate.call_count == 2
        assert "复用 PCM" in caplog.text
    else:
        valleys.assert_not_called()
        assert timeline.words == [w for g in groups for w in g]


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
    assert len(posts) == 1
    for body in posts:
        assert "rate" not in body["input"]
        assert body["input"]["voice"] == "test-voice"
        expected = {"word_timestamp_enabled": True}
        if rate is not None:
            expected["rate"] = rate
        assert body["parameters"] == expected


@pytest.mark.parametrize("direct", [False, True])
def test_synthesis_captions_and_sample_clock(workspace, monkeypatch, settings, script, direct):
    script.persona_id = "c0"
    script.segments[0].narration = "铷87，试试。"
    script.segments[0].pause_after_ms = 600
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
            "parameters": {"word_timestamp_enabled": True},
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
    assert [(s.start_ms, s.end_ms) for s in timeline.segments] == [(0, 200), (800, 1101)]
    assert timeline.duration_ms == 1101
    assert timeline.words[0].start_ms == 0 and timeline.words[-1].end_ms == 1101
    assert timeline.words[1].text == "87，"
    assert "RF85 F1.2，" in [w.text for w in timeline.words]
    assert caption_pages(timeline, True)[0]["pause_after"] == [timeline.words[1].end_ms]
    assert read_model(out / "timeline.json", AudioTimeline) == timeline
    with wave.open(str(out / timeline.audio_path)) as wav:
        assert wav.getparams()[:3] == (1, 2, 24000)
        assert wav.getnframes() == 1101 * 24
        wav.setpos(4811)
        assert wav.readframes(1) != bytes(2)
        assert wav.readframes(600 * 24) == bytes(600 * 48)
        assert wav.readframes(1) != bytes(2)


@pytest.mark.parametrize("failure", ["missing", "invalid", "download", "no_audio"])
def test_bad_second_shot_publishes_nothing(workspace, monkeypatch, settings, script, failure):
    monkeypatch.setenv("DASHSCOPE_API_KEY", "test-key")
    monkeypatch.setenv("FOUNDER_VOICE_ID", "private-id")
    script.persona_id = "c0"
    script.segments[0].pause_after_ms = 600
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

def test_paragraph_aligns_valleys_without_editing_pcm(workspace, monkeypatch, settings, script):
    monkeypatch.setenv("DASHSCOPE_API_KEY", "test-key")
    monkeypatch.setenv("C2_VOICE_ID", "test-voice")
    script.persona_id = "c2"
    script.segments = [
        script.segments[0].model_copy(update=dict(segment_id=f"s{i}", narration=text,
                                                  pause_after_ms=173))
        for i,text in enumerate(["第一句。","第二句！","第三句？"])
    ]
    tone = b"\x00\x20" * 24
    pcm = tone*880 + bytes(160*48) + tone*940 + bytes(120*48) + tone*900 + tone[:14]
    posts = []

    def handler(req):
        posts.append(json.loads(req.content)["input"]["text"])
        return httpx.Response(200, json={"output":{"audio":{"data":"YQ=="}}})

    monkeypatch.setattr(httpx, "AsyncClient", partial(httpx.AsyncClient, transport=httpx.MockTransport(handler)))
    monkeypatch.setattr("core.audio.dashscope_vc.decode_audio", lambda _: pcm)
    out = workspace / "audio"
    timeline = asyncio.run(create_provider(script, settings).synthesize(script, out))
    assert posts == ["第一句。第二句！第三句？"]
    assert [(s.start_ms,s.end_ms) for s in timeline.segments] == [(0,960),(960,2040),(2040,3000)]
    assert len(timeline.words) == 9
    with wave.open(str(out / timeline.audio_path)) as wav:
        assert wav.readframes(wav.getnframes()) == pcm

@pytest.mark.parametrize("lengths,expected", [([20], [20]), ([210,240,210,240], [450,450])])
def test_vc_block_limit_no_valley(workspace, monkeypatch, settings, script, lengths, expected):
    monkeypatch.setenv("DASHSCOPE_API_KEY", "test-key")
    monkeypatch.setenv("C2_VOICE_ID", "test-voice")
    script.persona_id = "c2"
    script.segments = [
        script.segments[0].model_copy(update=dict(segment_id=f"s{i}", narration="光"*n,
                                                  pause_after_ms=100))
        for i,n in enumerate(lengths)
    ]
    posts = []

    def handler(req):
        posts.append(len(json.loads(req.content)["input"]["text"]))
        return httpx.Response(200, json={"output":{"audio":{"data":"YQ=="}}})

    monkeypatch.setattr(httpx, "AsyncClient", partial(httpx.AsyncClient, transport=httpx.MockTransport(handler)))
    monkeypatch.setattr("core.audio.dashscope_vc.decode_audio", lambda _: b"\x00\x20"*24000)
    timeline = asyncio.run(create_provider(script, settings).synthesize(script, workspace / "audio"))
    assert posts == expected
    assert timeline.duration_ms == len(posts)*1000
    assert all(a.end_ms == b.start_ms for a,b in zip(timeline.segments,timeline.segments[1:]))


@pytest.mark.parametrize("mime", ["text/event-stream", "application/octet-stream"])
def test_native_sse_paragraph(workspace, monkeypatch, settings, script, mime):
    script.persona_id = "c0"
    first, second = script.segments
    first.narration, first.pause_after_ms = "光阑，去。", 0
    second.narration = "铷87 啊？"
    monkeypatch.setenv("DASHSCOPE_API_KEY", "test-key")
    monkeypatch.setenv("FOUNDER_VOICE_ID", "voice")
    raw = b"\x01\x02" * 7200 + bytes(24000) + b"\x03\x04" * 28800
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
        wav.writeframes(raw)
    audio = buf.getvalue()

    def chunk(data):
        return {"type": "sentence-synthesis", "audio": {"data": base64.b64encode(data).decode()}}

    def sentence(items):
        words = [dict(text=text, begin_index=i, end_index=i+1, begin_time=a, end_time=b)
                 for i, (text, a, b) in enumerate(items)]
        return {"type": "sentence-end", "sentence": {"words": words}}

    def handler(req):
        assert req.headers["X-DashScope-SSE"] == "enable"
        body = json.loads(req.content)
        assert body["parameters"]["word_timestamp_enabled"] is True
        assert body["input"]["text"] == "光阑，去。铷八十七 啊？"
        fast = sentence([("光", 80, 125), ("阑", 125, 175), ("去。", 190, 300)])
        slow = sentence([("铷", 800, 980), ("八", 990, 1100), ("十", 1100, 1290),
                         ("七", 1300, 1480), ("啊！", 1530, 2090)])
        events = [chunk(audio[:444]), chunk(audio[444:14444]), fast,
                  chunk(audio[14444:]), slow, fast]
        stream = "".join("data:" + json.dumps({"output": e}) + "\r\n\r\n" for e in events)
        return httpx.Response(200, headers={"Content-Type": mime}, text=stream + "data: [DONE]\n")

    monkeypatch.setattr(
        httpx, "AsyncClient", partial(httpx.AsyncClient, transport=httpx.MockTransport(handler))
    )
    out = workspace / "audio"
    timeline = asyncio.run(create_provider(script, settings).synthesize(script, out))
    with wave.open(str(out / timeline.audio_path)) as wav:
        assert wav.getparams()[:3] == (1, 2, 24000)
        assert wav.readframes(wav.getnframes()) == raw
    assert [(s.start_ms, s.end_ms) for s in timeline.segments] == [(80, 300), (800, 2000)]
    assert [(w.text, w.start_ms, w.end_ms) for w in timeline.words] == [
        ("光", 80, 125), ("阑，", 125, 175), ("去。", 190, 300),
        ("铷", 800, 980), ("87", 990, 1480), ("啊？", 1530, 2000),
    ]


def test_sse_block_rate_guard_retries_rushed_opening(workspace, monkeypatch, settings, script):
    script.persona_id = "c2"
    text = "激光扫描系统里的空间光调制器速度往往受到整帧写入带宽限制，因此需要新的扫描配合方案。"
    script.segments = [script.segments[0].model_copy(update=dict(segment_id="s01", narration=text, pause_after_ms=0))]
    monkeypatch.setenv("DASHSCOPE_API_KEY", "test-key")
    monkeypatch.setenv("C2_VOICE_ID", "test-voice")
    rates_seen = []

    def handler(req):
        body = json.loads(req.content)
        rates_seen.append(body["parameters"].get("rate"))
        # First call rushes at ~6.4 ch/s (~6.4s for 41 chars); retry settles at ~4.8 ch/s (~8.5s)
        dur_ms = 6400 if len(rates_seen) == 1 else 8500
        pcm = b"\x01\x02" * (dur_ms * 24)
        step = dur_ms // len(text)
        words = [(c, i * step, (i + 1) * step) for i, c in enumerate(text)]
        return sse_response(pcm, words)

    monkeypatch.setattr(
        httpx, "AsyncClient", partial(httpx.AsyncClient, transport=httpx.MockTransport(handler))
    )
    tl = asyncio.run(create_provider(script, settings).synthesize(script, workspace / "audio"))
    assert len(rates_seen) == 2
    assert rates_seen[0] is None and rates_seen[1] is not None and rates_seen[1] < 1.0
    assert tl.duration_ms >= 8400

