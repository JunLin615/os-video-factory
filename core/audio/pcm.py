"""Decode voice clips and publish a sample-counted WAV and its timeline together."""

import hashlib
from array import array
from itertools import groupby
from math import sqrt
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


def _energy(pcm: bytes) -> tuple[list[float], float]:
    step = RATE // 100
    frames = len(pcm) // 2
    samples = array("h", pcm)
    levels = [
        sqrt(sum(x*x for x in samples[i:i+step]) / step)
        for i in range(0, frames-step+1, step)
    ]
    threshold = max(1, sorted(levels)[int(.8*len(levels))] * .12) if levels else 1
    return levels, threshold


def align_words(pcm: bytes, words: list[WordTiming]) -> list[WordTiming]:
    """Warp estimated token boundaries onto voiced time, keeping endpoints exact."""
    if len(words) < 2:
        return words
    levels, threshold = _energy(pcm)
    active = [i for i, level in enumerate(levels) if level >= threshold]
    if len(active) < len(words) or len(active) == len(levels):
        return words
    start, end = words[0].start_ms, words[-1].end_ms
    previous = start
    result = []
    for i, word in enumerate(words[:-1]):
        index = round((word.end_ms - start) * len(active) / (end - start))
        index = min(len(active)-1, max(1, index))
        # Split a silent interval between tokens without assigning words inside it.
        midpoint = start + 5 * (active[index-1] + 1 + active[index])
        stop = min(end - (len(words)-1-i), max(previous+1, midpoint))
        result.append(word.model_copy(update={"start_ms": previous, "end_ms": stop}))
        previous = stop
    return [*result, words[-1].model_copy(update={"start_ms": previous})]


def valley_cuts(pcm: bytes, texts: list[str]) -> list[int]:
    """Sample offsets only. Never drop, overlap or fade samples, even without a pause."""
    frames = len(pcm) // 2
    step = RATE // 100  # 10 ms RMS
    if frames < len(texts) * RATE // 1000:
        raise ValueError("语音时长不足以分配分镜")
    if len(texts) == 1:
        return [0, frames]
    levels, threshold = _energy(pcm)
    valleys = []
    for quiet, group in groupby(enumerate(levels), lambda p: p[1] < threshold):
        if quiet:
            run = list(group)
            if len(run) >= 4 and run[0][0] and run[-1][0] < len(levels)-1:
                valleys.append(((run[0][0]*2+len(run))*step//2, len(run)))
    weights = [max(1, sum(c.isalnum() for c in s)) for s in texts]
    total = sum(weights)
    cuts = [0]
    consumed = 0
    for i, weight in enumerate(weights[:-1]):
        consumed += weight
        expected = round(frames * consumed / total)
        window = min(2*RATE, int(.45*frames*min(weight, weights[i+1])/total))
        earliest = cuts[-1] + RATE // 1000
        latest = frames - (len(weights) - i - 1) * RATE // 1000
        expected = min(latest, max(earliest, expected))
        lo = max(earliest, expected-window)
        hi = min(latest, expected+window)
        candidates = [(abs(x-expected)/max(window,1) - .45*min(width/30,1), x)
                      for x,width in valleys if lo <= x <= hi]
        cuts.append(min(candidates)[1] if candidates else expected)
    return [*cuts, frames]


async def assemble(
    script: VideoScript,
    out: Path,
    segment_audio: Callable[[Shot], Awaitable[tuple[bytes, Boundaries]]],
    *, pause_floor_ms: int = 0,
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
                if index and script.segments[index - 1].pause_after_ms >= pause_floor_ms:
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
