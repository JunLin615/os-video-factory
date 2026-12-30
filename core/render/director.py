"""Full-frame audio-first rendering, independent of the HTML stage and TTS."""

import json
import math
import subprocess
from bisect import bisect_right
from io import BytesIO
from itertools import accumulate, pairwise
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

_PUNCTUATION = tuple("，。；：、！？")
_CONNECTORS = tuple("和 也 在 但 都 就 或者 或 可以 把 对 如果 只要 不过 所以 然后 而且".split())


def build_captions(words, max_chars=17, min_merge=5):
    """Return Director word starts. Count characters, but never split a timed word."""
    if not words or max_chars < 1 or min_merge < 0:
        raise ValueError("expected words and valid caption lengths")
    tokens = [word["text"] for word in words]
    text = "".join(tokens)
    offsets = list(accumulate(map(len, tokens), initial=0))

    # Keep punctuation with the preceding clause. Prefer merging a short lead-in
    # forward, then attach any remaining short tail to its left when it fits.
    ends = [i for i, token in enumerate(tokens[:-1], 1) if token.endswith(_PUNCTUATION)]
    ends.append(len(tokens))
    clauses = [0]
    for i, end in enumerate(ends):
        start = clauses[-1]
        if offsets[end] - offsets[start] <= min_merge:
            if i + 1 < len(ends) and offsets[ends[i + 1]] - offsets[start] <= max_chars:
                continue
            if len(clauses) > 1 and offsets[end] - offsets[clauses[-2]] <= max_chars:
                clauses.pop()
        clauses.append(end)

    starts = []
    margin = min(min_merge + 1, math.ceil(max_chars / 3))
    for start, end in pairwise(clauses):
        while start < end:
            starts.append(start)
            if offsets[end] - offsets[start] <= max_chars:
                break
            # A single oversized token still owns exactly one timestamp.
            last = bisect_right(offsets, offsets[start] + max_chars, start + 1, end) - 1
            if last <= start:
                start += 1
                continue
            middle = (offsets[start] + offsets[end]) / 2
            candidates = range(start + 1, last + 1)
            natural = [
                i
                for i in candidates
                if min(offsets[i] - offsets[start], offsets[end] - offsets[i]) >= margin
                and (
                    text.startswith(_CONNECTORS, offsets[i])
                    or tokens[i - 1].endswith(("的", "了"))
                )
            ]
            start = min(natural or candidates, key=lambda i: abs(offsets[i] - middle))
    return starts


def _audio_envelope(path, step_ms):
    # Honour stream timestamps as well as silence baked into the samples.
    raw = subprocess.check_output([
        imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-i", str(path),
        "-map", "0:a:0", "-af", "aresample=24000:async=1:first_pts=0",
        "-ac", "1", "-f", "f32le", "-",
    ])
    samples = np.frombuffer(raw, dtype="<f4")
    window = 24 * step_ms
    frames = samples[: len(samples) // window * window].reshape(-1, window)
    rms = np.sqrt(np.mean(np.square(frames), axis=1, dtype=np.float64))
    return rms, len(samples) / 24000


def verify_audio_sync(video, audio, step_ms=5, max_offset_ms=250):
    """Correlate overlapping RMS windows. Positive offset means the muxed audio lags."""
    if step_ms <= 0 or max_offset_ms < 0:
        raise ValueError("invalid sync search interval")
    source, duration = _audio_envelope(audio, step_ms)
    actual, _ = _audio_envelope(video, step_ms)
    # Exclude the movie's silent tail and compare only samples shared at each lag.
    limit = min(max_offset_ms // step_ms, min(len(source), len(actual)) // 2)
    best, offset = None, 0
    for lag in range(-limit, limit + 1):
        x, y = source[max(0, -lag) :], actual[max(0, lag) :]
        n = min(len(x), len(y))
        if n < 3 or not np.ptp(x[:n]) or not np.ptp(y[:n]):
            continue
        x, y = x[:n], y[:n]
        x, y = x - x.mean(), y - y.mean()
        scale = np.sqrt(np.sum(x * x) * np.sum(y * y))
        if scale > 0:
            corr = float(np.clip(np.sum(x * y) / scale, -1, 1))
            if best is None or (corr, -abs(lag * step_ms)) > (best, -abs(offset)):
                best, offset = corr, lag * step_ms
    if best is None:  # No measurable timing information, e.g. an all-silent track.
        best = 0.0
    return {
        "audio_envelope_correlation": best,
        "offset_ms": offset,
        "step_ms": step_ms,
        "duration_s": duration,
        "passed": best >= 0.98 and abs(offset) <= 15,
    }


def build_storyboard(video, cuts, out_path, cols=None, bg="#111318"):
    """Save one labelled frame per interval in Director.cuts (seconds)."""
    if len(cuts) < 2 or cuts[0] < 0 or any(b <= a for a, b in pairwise(cuts)):
        raise ValueError("expected increasing shot boundaries")
    if cols is not None and cols < 1:
        raise ValueError("expected positive column count")
    count = len(cuts) - 1
    font = ImageFont.load_default(size=17)
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    for i, (a, b) in enumerate(pairwise(cuts)):
        t = (a + b) / 2
        raw = subprocess.check_output([
            ff, "-v", "error", "-ss", str(t), "-i", str(video), "-frames:v", "1",
            "-vf", "scale=480:480:force_original_aspect_ratio=decrease:flags=lanczos",
            "-f", "image2pipe", "-c:v", "png", "-",
        ])
        if not raw:
            raise ValueError(f"missing frame for shot {i + 1} at {t:.3f}s")
        with Image.open(BytesIO(raw)) as frame:
            if i == 0:
                w, h = frame.size
                cols = cols or min(count, 4 if w > h else 5)
                sheet = Image.new("RGB", (w * cols, h * math.ceil(count / cols)), bg)
                draw = ImageDraw.Draw(sheet)
            x, y = i % cols * w, i // cols * h
            sheet.paste(frame, (x, y))
            label = f"#{i + 1:02d}  {t:.2f}s"
            draw.rectangle((x, y, x + draw.textlength(label, font) + 12, y + 26), fill=bg)
            draw.text((x + 6, y + 3), label, font=font, fill="white")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, quality=94)
    return {"frames": count, "path": str(out_path)}


class Director:
    def __init__(self, timeline, starts, captions):
        data = json.loads(Path(timeline).read_bytes())
        self.words = data["words"]
        self.duration = data["duration_ms"] / 1000
        self.audio = Path(timeline).parent / data["audio_path"]
        self.times = [w["start_ms"] / 1000 for w in self.words]
        if self.times != sorted(self.times) or self.words[-1]["end_ms"] > data["duration_ms"]:
            raise ValueError("invalid word timing")
        for group in (starts, captions):
            if (
                not group
                or group[0] != 0
                or sorted(set(group)) != group
                or group[-1] >= len(self.words)
            ):
                raise ValueError("invalid word offsets")
        self.starts = starts
        self.cuts = [0] + [self.times[i] for i in starts[1:]] + [self.duration]
        if any(b <= a for a, b in zip(self.cuts, self.cuts[1:])):
            raise ValueError("nonpositive cue duration")
        self.captions = captions + [len(self.words)]

    def at(self, t):
        if t >= self.duration:
            return None
        i = bisect_right(self.cuts, t) - 1
        j = bisect_right(self.captions, bisect_right(self.times, t) - 1) - 1
        j = max(0, j)
        text = "".join(w["text"] for w in self.words[self.captions[j] : self.captions[j + 1]])
        return self.starts[i], (t - self.cuts[i]) / (self.cuts[i + 1] - self.cuts[i]), text

    def encode(self, frame, target, size=(1080, 1920), fps=30, tail=2, codec="libx264"):
        args = [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{size[0]}x{size[1]}",
            "-r",
            str(fps),
            "-i",
            "-",
            "-c:v",
            codec,
            "-pix_fmt",
            "yuv420p",
        ]
        args += ["-cq", "16", "-b:v", "0"] if codec == "h264_nvenc" else ["-crf", "17"]
        with subprocess.Popen(args + [str(target)], stdin=subprocess.PIPE) as process:
            try:
                for i in range(math.ceil((self.duration + tail) * fps)):
                    picture = frame(i / fps)
                    if picture.size != size or picture.mode != "RGB":
                        raise ValueError("frame size or mode")
                    process.stdin.write(picture.tobytes())
            finally:
                process.stdin.close()
            if process.wait():
                raise RuntimeError("encoding failed")

    def mux(self, video, target, audio=None, tail=2, target_lufs=-14):
        ff = imageio_ffmpeg.get_ffmpeg_exe()
        audio = audio or self.audio
        if Path(audio).suffix.lower() == ".wav":
            import wave

            with wave.open(str(audio)) as wav:
                if abs(wav.getnframes() / wav.getframerate() - self.duration) > 0.04:
                    raise ValueError("WAV and timeline durations disagree")
        base = f"aresample=48000,aformat=channel_layouts=stereo,atrim=end={self.duration}"
        norm = f"loudnorm=I={target_lufs}:TP=-1.5:LRA=11"
        first = subprocess.run(
            [
                ff,
                "-i",
                str(audio),
                "-af",
                base + "," + norm + ":print_format=json",
                "-f",
                "null",
                "-",
            ],
            capture_output=True,
            check=True,
        )
        stats = json.loads(first.stderr[first.stderr.rindex(b"{") : first.stderr.rindex(b"}") + 1])
        for key in ("I", "TP", "LRA", "thresh"):
            norm += ":measured_" + key + "=" + stats["input_" + key.lower()]
        norm += ":offset=" + stats["target_offset"] + ":linear=true"
        subprocess.run(
            [
                ff,
                "-v",
                "error",
                "-y",
                "-i",
                str(video),
                "-i",
                str(audio),
                "-map",
                "0:v",
                "-map",
                "1:a",
                "-c:v",
                "copy",
                "-af",
                f"{base},{norm},aresample=48000,atrim=end={self.duration},apad,atrim=end={self.duration + tail}",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-movflags",
                "+faststart",
                str(target),
            ],
            check=True,
        )
