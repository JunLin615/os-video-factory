"""Decode voice clips and publish a sample-counted WAV and its timeline together."""

import hashlib
import subprocess
import tempfile
import wave
from collections.abc import Awaitable, Callable
from pathlib import Path

from core.models import AudioTimeline, SegmentTiming, Shot, VideoScript, WordTiming
from core.storage import write_json
from core.tools import resolve_ffmpeg_bin

RATE = 24000
Boundaries = Callable[[int, int], tuple[list[WordTiming], SegmentTiming]]


def decode_audio(audio: bytes, *, input_format: str | None = None) -> bytes:
    result = subprocess.run(
        [
            resolve_ffmpeg_bin(),
            "-hide_banner",
            "-loglevel",
            "error",
            *(["-f", input_format] if input_format else []),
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
        raise ValueError("FFmpeg 无法解码语音")
    return result.stdout


async def assemble(
    script: VideoScript,
    out: Path,
    segment_audio: Callable[[Shot], Awaitable[tuple[bytes, Boundaries]]],
) -> AudioTimeline:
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
                pcm, boundaries = await segment_audio(shot)
                start = frames * 1000 // RATE
                frames += len(pcm) // 2
                end = frames * 1000 // RATE
                tokens, segment = boundaries(start, end)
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
