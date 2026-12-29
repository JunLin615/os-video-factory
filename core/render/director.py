"""Full-frame audio-first rendering, independent of the HTML stage and TTS."""

import json
import math
import subprocess
from bisect import bisect_right
from pathlib import Path

import imageio_ffmpeg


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
