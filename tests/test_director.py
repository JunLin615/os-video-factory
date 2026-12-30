import json
import subprocess
import wave

import imageio_ffmpeg
import numpy as np
import pytest
from PIL import Image

from core.quality_gate import language_issues
from core.quality_gate.motion import residual
from core.render.director import Director, build_captions, build_storyboard, verify_audio_sync


@pytest.mark.parametrize(
    "phrase",
    [
        "算账", "才算得清", "才算的清", "工程账", "物理账",
        "值不值", "值不值得", "到底值不值", "先别急着", "我会先问一句", "我通常会先问",
        "听完你就懂", "听完你就明白了", "这笔差价花在哪里",
    ],
)
def test_v3_banned(settings, phrase):
    assert "禁用词 " + phrase in language_issues("这里" + phrase, settings.rules, [])


@pytest.mark.parametrize(
    "text",
    [
        "把这个数定下来，才好判断",
        "先定好焦距再选镜头",
        "先别急着拆镜架，看看温度计",
        "别急着拆镜架，先看看温度计",
    ],
)
def test_v3_banned_templates(settings, text):
    assert any(issue.startswith("模板句 ") for issue in language_issues(text, settings.rules, []))


def test_bench_speech_samples(settings):
    persona = settings.personas["c5_a"]
    assert any("别急着动镜架" in sample for sample in persona.speech_samples)
    for sample in persona.speech_samples:
        assert not language_issues(sample, settings.rules, persona.banned)


@pytest.mark.parametrize("mark", "，。；：、！？")
def test_caption_clauses(mark):
    words = [{"text": t} for t in ["光斑偏了" + mark, "记录一下温度。", "再调回原来的位置！"]]
    assert build_captions(words) == [0, 2]
    assert build_captions(words, min_merge=4) == [0, 1, 2]
    assert build_captions(words, max_chars=11) == [0, 1, 2]
    assert build_captions(words[::-1]) == [0, 1]


def test_short_lead_in_stays_with_next_clause():
    words = [{"text": t} for t in ["记录一下温度。", "接着，", "观察光斑的位置。"]]
    assert build_captions(words) == [0, 1]


@pytest.mark.parametrize(
    "left,right",
    [
        ("现在光斑已经偏了", "检查平台温度的变化。"),
        ("观察屏上的光斑", "然后慢慢转动这个旋钮。"),
        ("这里显示的是探头测到的", "光功率随时间变化的曲线。"),
    ],
)
def test_semantic_caption_break(left, right):
    words = [{"text": c} for c in left + right]
    assert build_captions(words, max_chars=13) == [0, len(left)]


def test_long_caption_preserves_word_offsets(tmp_path):
    tokens = ["测量", "光斑", "直径", "变化"] * 6
    words = [
        {"text": token, "start_ms": i * 100, "end_ms": (i + 1) * 100}
        for i, token in enumerate(tokens)
    ]
    timeline = tmp_path / "timeline.json"
    timeline.write_text(json.dumps({"audio_path": "a.wav", "duration_ms": 2400, "words": words}))
    starts = build_captions(words)
    director = Director(timeline, [0, 7], starts)
    lines = [director.at(i / 10)[2] for i in starts]
    assert "".join(lines) == "".join(tokens)
    assert all(0 < len(line) <= 17 for line in lines)


def _test_movie(tmp_path, size, audio_filter="anull"):
    # An aperiodic amplitude envelope makes a 100 ms lag unambiguous.
    voice = tmp_path / "voice.wav"
    rate = 24000
    t = np.arange(rate * 2) / rate
    levels = np.repeat(np.random.default_rng(42).uniform(0.05, 0.8, 40), rate // 20)
    with wave.open(str(voice), "wb") as wav:
        wav.setparams((1, 2, rate, 0, "NONE", ""))
        wav.writeframes((levels * np.sin(2 * np.pi * 600 * t) * 32767).astype("<i2").tobytes())
    w, h = size
    frames = np.zeros((20, h, w, 3), dtype=np.uint8)
    frames[5, :, :, 0] = 255
    frames[15, :, :, 2] = 255
    video = tmp_path / "final.mp4"
    subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-f", "rawvideo",
            "-s", f"{w}x{h}", "-pix_fmt", "rgb24", "-r", "10", "-i", "-", "-i", str(voice),
            "-af", f"{audio_filter},apad=pad_dur=0.6",
            "-ar", "48000", "-c:a", "aac", "-b:a", "192k",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(video),
        ],
        input=frames.tobytes(),
        check=True,
    )
    return video, voice


@pytest.mark.parametrize(
    "audio_filter,delay_ms",
    [("anull", 0), ("adelay=100:all=1", 100), ("atrim=start=0.1,asetpts=PTS-STARTPTS", -100)],
)
def test_audio_sync(tmp_path, audio_filter, delay_ms):
    video, voice = _test_movie(tmp_path, (160, 90), audio_filter)
    sync = verify_audio_sync(video, voice)
    assert sync["step_ms"] == 5 and sync["duration_s"] == 2
    assert sync["audio_envelope_correlation"] >= 0.98
    assert sync["offset_ms"] == delay_ms
    assert sync["passed"] is (delay_ms == 0)


def test_silent_movie_cannot_pass_sync(tmp_path):
    video, voice = _test_movie(tmp_path, (160, 90), "volume=0")
    sync = verify_audio_sync(video, voice)
    assert not sync["passed"] and sync["audio_envelope_correlation"] == 0


@pytest.mark.parametrize("size", [(160, 90), (90, 160)])
def test_storyboard_midpoints(tmp_path, size):
    video, _ = _test_movie(tmp_path, size)
    out = tmp_path / "review/storyboard.jpg"
    assert build_storyboard(video, [0, 1, 2], out) == {"frames": 2, "path": str(out)}
    assert out.stat().st_size > 0
    with Image.open(out) as sheet:
        w, h = sheet.width // 2, sheet.height
        assert sheet.format == "JPEG" and w * size[1] == h * size[0]
        assert sheet.getpixel((w // 2, h // 2))[0] > 240
        assert sheet.getpixel((w + w // 2, h // 2))[2] > 240


def test_director_word_boundaries(tmp_path):
    path = tmp_path / "timeline.json"
    path.write_text(
        json.dumps(
            {
                "audio_path": "voice.wav",
                "duration_ms": 3000,
                "words": [
                    {"text": str(i), "start_ms": i * 700, "end_ms": i * 700 + 500} for i in range(4)
                ],
            }
        )
    )
    d = Director(path, [0, 2], [0, 1, 3])
    assert d.audio == tmp_path / "voice.wav"
    assert d.at(1.399)[0] == 0
    assert d.at(1.4) == (2, 0, "12")
    assert d.at(3) is None
    with pytest.raises(ValueError):
        Director(path, [0, 2, 1], [0])


def test_zoom_is_not_subject_motion():
    a = bytes(200 if 18 < x < 78 and 18 < y < 78 else 0 for y in range(96) for x in range(96))
    b = bytes(200 if 17 < x < 79 and 17 < y < 79 else 0 for y in range(96) for x in range(96))
    assert residual(a, a) == 0
    assert residual(a, b) < 0.008
    assert residual(a, bytes(9216)) > 0.2
