"""Edge native events plus sample-accurate concatenation. No ffprobe or ASR required."""

import asyncio
import hashlib
import re
import subprocess
import tempfile
import wave
from pathlib import Path

from core.audio.base import TTSProvider
from core.models import AudioTimeline, SegmentTiming, Shot, Span, VideoScript, WordTiming
from core.storage import write_json
from core.tools import resolve_ffmpeg_bin

RATE = 24000
TICKS_PER_MS = 10_000
TAIL_TOLERANCE_MS = 24  # One MPEG-2 Layer III frame at 24 kHz.


def split_sentence(sentence: Span) -> list[WordTiming]:
    """Estimated only. Keep Latin terms and decimal numbers together."""
    tokens = re.findall(r"(?:[a-zA-Z]+|\d+(?:\.\d+)?|[^\s])[，。；、！？,.!?]*", sentence.text)
    length = sentence.end_ms - sentence.start_ms
    if len(tokens) > length:
        tokens = [*tokens[: length - 1], "".join(tokens[length - 1 :])]
    weights = [2 * len(t) if t[0].isalnum() else 1 for t in tokens]
    total = sum(weights)
    start = sentence.start_ms
    result = []
    consumed = 0
    for i, (text, weight) in enumerate(zip(tokens, weights, strict=True), 1):
        consumed += weight
        end = sentence.start_ms + i + (length - len(tokens)) * consumed // total
        result.append(
            WordTiming(segment_id=sentence.segment_id, text=text, start_ms=start, end_ms=end)
        )
        start = end
    return result


def decode_mp3(audio: bytes) -> bytes:
    result = subprocess.run(
        [
            resolve_ffmpeg_bin(),
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "mp3",
            "-i",
            "pipe:0",
            "-ac",
            "1",
            "-ar",
            str(RATE),
            "-f",
            "s16le",
            "pipe:1",
        ],
        input=audio,
        capture_output=True,
        check=False,
        timeout=120,
    )
    if result.returncode or not result.stdout or len(result.stdout) % 2:
        raise ValueError("FFmpeg 无法解码 Edge 音频")
    return result.stdout


def parse_boundaries(
    events: list[dict], shot: Shot, start_ms: int, end_ms: int
) -> tuple[list[WordTiming], SegmentTiming]:
    words, sentences = [], []
    for event in events:
        if event["type"] not in ("WordBoundary", "SentenceBoundary"):
            continue
        offset, duration = int(event["offset"]), int(event["duration"])
        if offset < 0 or duration <= 0:
            raise ValueError("Edge 返回无效时间戳")
        start = start_ms + offset // TICKS_PER_MS
        if start > end_ms + TAIL_TOLERANCE_MS or end_ms <= start_ms:
            raise ValueError(f"边界超出实际音频 {shot.segment_id}")
        start = min(start, end_ms - 1)
        end = min(end_ms, max(start + 1, start_ms + (offset + duration) // TICKS_PER_MS))
        kind = WordTiming if event["type"] == "WordBoundary" else Span
        group = words if kind is WordTiming else sentences
        if group and start < group[-1].end_ms:
            previous = group[-1]
            if previous.end_ms - start > TAIL_TOLERANCE_MS:
                raise ValueError(f"边界重叠 {shot.segment_id}")
            if start <= previous.start_ms:
                if end != end_ms or previous.end_ms != end_ms:
                    raise ValueError(f"边界逆序 {shot.segment_id}")
                previous.text += event["text"]
                continue
            previous.end_ms = start
        timing = kind(segment_id=shot.segment_id, text=event["text"], start_ms=start, end_ms=end)
        group.append(timing)
    if not words and not sentences:
        raise ValueError(f"缺少原生词界或句界 {shot.segment_id}")
    if not words:
        words = [word for sentence in sentences for word in split_sentence(sentence)]
    return words, SegmentTiming(
        segment_id=shot.segment_id,
        start_ms=start_ms,
        end_ms=end_ms,
        text=shot.narration,
        sentences=sentences,
    )


class EdgeTTSProvider(TTSProvider):
    def stream(self, shot: Shot, boundary: str):
        import edge_tts

        rate = self.voice.rate_pct + self.platform_rate + shot.rate_pct
        return edge_tts.Communicate(
            self.preprocess(shot.narration),
            self.voice.voice,
            rate=f"{rate:+d}%",
            pitch=f"{self.voice.pitch_hz:+d}Hz",
            boundary=boundary,
        ).stream()

    async def _segment(self, shot: Shot) -> tuple[bytes, list[dict]]:
        for boundary in ("WordBoundary", "SentenceBoundary"):
            audio = bytearray()
            events = []
            async with asyncio.timeout(180):
                async for chunk in self.stream(shot, boundary):
                    if chunk["type"] == "audio":
                        audio.extend(chunk["data"])
                    elif chunk["type"] in ("WordBoundary", "SentenceBoundary"):
                        events.append(chunk)
            if audio and events:
                return await asyncio.to_thread(decode_mp3, bytes(audio)), events
        raise ValueError(f"Edge 未返回音频及原生边界 {shot.segment_id}")

    async def synthesize(self, script: VideoScript, out: Path) -> AudioTimeline:
        out.mkdir(parents=True, exist_ok=True)
        words, segments = [], []
        frames = 0
        digest = hashlib.sha256()
        # The WAV is moved out before cleanup. The pipeline retries any leftover directory.
        with tempfile.TemporaryDirectory(dir=out, ignore_cleanup_errors=True) as temp:
            raw = Path(temp) / "speech.wav"
            with wave.open(str(raw), "wb") as wav:
                wav.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
                for index, shot in enumerate(script.segments):
                    if index:
                        pause = script.segments[index - 1].pause_after_ms * RATE // 1000
                        silence = bytes(pause * 2)
                        wav.writeframesraw(silence)
                        digest.update(silence)
                        frames += pause
                    pcm, events = await self._segment(shot)
                    start = frames * 1000 // RATE
                    frames += len(pcm) // 2
                    end = frames * 1000 // RATE
                    tokens, segment = parse_boundaries(events, shot, start, end)
                    words.extend(tokens)
                    segments.append(segment)
                    wav.writeframesraw(pcm)
                    digest.update(pcm)
            name = f"{script.script_id}-{digest.hexdigest()[:16]}.wav"
            timeline = AudioTimeline(
                script_id=script.script_id,
                audio_path=name,
                duration_ms=frames * 1000 // RATE,
                words=words,
                segments=segments,
            )
            raw.replace(out / name)
            write_json(out / "timeline.json", timeline.model_dump(mode="json"))
        return timeline
