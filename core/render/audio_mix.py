"""48 kHz stereo side-chain mix, EBU R128 two-pass delivery and stream verification."""

import hashlib
import json
import math
import re
import subprocess
from fractions import Fraction
from pathlib import Path

from core.config import PlatformProfile
from core.tools import resolve_ffmpeg_bin, resolve_ffprobe_bin


def _execute(args: list[str]) -> subprocess.CompletedProcess:
    result = subprocess.run(
        args, capture_output=True, encoding="utf-8", errors="replace", timeout=3600, check=False
    )
    if result.returncode:
        raise RuntimeError(f"{Path(args[0]).name} 未完成 {result.stderr[-1800:]}")
    return result


def variations(profile: PlatformProfile, seed: str) -> dict[str, float]:
    digest = hashlib.sha256(seed.encode()).digest()
    return {
        name: low + (high - low) * digest[i] / 255
        for i, (name, (low, high)) in enumerate(profile.variations.model_dump().items())
    }


def bed_args(duration: float, bgm: Path | None, seed: str) -> list[str]:
    if bgm:
        if not bgm.is_file():
            raise ValueError(f"找不到 BGM {bgm}")
        return ["-stream_loop", "-1", "-i", str(bgm)]
    # Detuned fifth plus a slow independent swell. No samples, noise or random phase.
    key = hashlib.sha256(seed.encode()).digest()
    freq = [82.407, 87.307, 98, 110][key[3] % 4]
    pulse = 0.31 + key[4] / 1000
    wave = (
        f"(0.006+0.0025*sin(2*PI*{pulse}*t))*"
        f"(sin(2*PI*{freq}*t)+0.32*sin(2*PI*{freq * 1.501:.3f}*t)"
        f"+0.12*sin(2*PI*{freq * 2.002:.3f}*t))"
    )
    return ["-f", "lavfi", "-i", f"aevalsrc={wave}:s=48000:d={duration:.6f}"]


def mix_graph(duration: float, local: bool, gain: float) -> str:
    fade = min(0.65, duration / 3)
    stereo = "aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo"
    bg = "loudnorm=I=-33:LRA=7:TP=-6," if local else ""
    return (
        f"[0:a]atrim=duration={duration:.6f},asetpts=PTS-STARTPTS,{stereo},"
        "highpass=f=65,asplit=2[speech][key];"
        f"[1:a]atrim=duration={duration:.6f},asetpts=PTS-STARTPTS,{bg}{stereo},volume={gain:.4f}dB,"
        f"afade=t=in:d={fade:.6f},afade=t=out:st={duration - fade:.6f}:d={fade:.6f}[bed];"
        "[bed][key]sidechaincompress=threshold=0.014:ratio=5:attack=12:release=320:"
        "knee=3:makeup=1[ducked];"
        "[speech][ducked]amix=inputs=2:duration=first:normalize=0"
    )


def _measure(stderr: str) -> dict[str, float]:
    blocks = re.findall(r'\{\s*"input_i"[^{}]*\}', stderr)
    if not blocks:
        raise RuntimeError("FFmpeg 未返回 loudnorm 实测值")
    result = json.loads(blocks[-1])
    stats = {
        k: float(result[k])
        for k in ("input_i", "input_tp", "input_lra", "input_thresh", "target_offset")
    }
    if not all(math.isfinite(x) for x in stats.values()):
        raise ValueError("混音无可用响度，检查人声和素材")
    return stats


def video_filter(profile: PlatformProfile, params: dict[str, float]) -> str:
    w, h = profile.width, profile.height
    scale = params["scale"]
    sw, sh = (max(dim, 2 * round(dim * scale / 2)) for dim in (w, h))
    effects = []
    if sw != w or sh != h:
        effects += [f"scale={sw}:{sh}:flags=lanczos", f"crop={w}:{h}", "setsar=1"]
    if abs(params["brightness"]) >= 0.0001:
        effects.append(f"eq=brightness={params['brightness']:.6f}")
    return ",".join(effects)


def video_encoding(profile: PlatformProfile, params: dict[str, float]) -> list[str]:
    vf = video_filter(profile, params)
    return (
        ["-vf", vf, "-c:v", "libx264", "-preset", "medium", "-crf", "15", "-pix_fmt", "yuv420p"]
        if vf
        else ["-c:v", "copy"]
    )


def verify_media(path: Path, profile: PlatformProfile, duration: float) -> dict:
    data = json.loads(
        _execute(
            [resolve_ffprobe_bin(), "-v", "error", "-show_streams", "-of", "json", str(path)]
        ).stdout
    )
    streams = {s["codec_type"]: s for s in data["streams"]}
    video, audio = streams.get("video", {}), streams.get("audio", {})
    if (
        video.get("width"),
        video.get("height"),
        video.get("codec_name"),
        audio.get("codec_name"),
        audio.get("sample_rate"),
        audio.get("channels"),
    ) != (profile.width, profile.height, "h264", "aac", "48000", 2):
        raise ValueError("成片音视频格式或分辨率不符")
    if Fraction(video["avg_frame_rate"]) != profile.fps:
        raise ValueError("成片帧率不符")
    vt, at = float(video["duration"]), float(audio["duration"])
    if (
        abs(vt - duration) > 1 / profile.fps + 0.01
        or abs(at - duration) > 0.10
        or abs(vt - at) > 0.12
    ):
        raise ValueError(f"音画时长偏差过大 {vt=}, {at=}, {duration=}")
    return {"video_s": vt, "audio_s": at, "fps": profile.fps}


def mix_audio(
    video: Path,
    voice: Path,
    out: Path,
    profile: PlatformProfile,
    duration: float,
    *,
    silence_ms: int = 0,
    bgm: Path | None = None,
    seed: str = "",
) -> dict:
    ff = resolve_ffmpeg_bin()
    spoken = duration - silence_ms / 1000
    if silence_ms < 0 or spoken <= 0:
        raise ValueError("尾帧静音时长无效")
    params = variations(profile, seed)
    common = [
        ff,
        "-nostdin",
        "-hide_banner",
        "-nostats",
        "-y",
        "-i",
        str(voice),
        *bed_args(spoken, bgm, seed),
    ]
    graph = mix_graph(spoken, bgm is not None, params["audio_gain_db"])
    # Pad after both the music fade and R128 processing. No bed under the reference.
    pad = ""
    if silence_ms:
        pad = (
            f",atrim=end_sample={round(spoken * 48000)},"
            f"apad=whole_len={round(duration * 48000)}"
        )
    target = f"loudnorm=I={profile.lufs}:TP=-1.5:LRA=7"
    analyzed = _execute(
        [
            *common,
            "-filter_complex",
            graph + "," + target + ":print_format=json[out]",
            "-map",
            "[out]",
            "-f",
            "null",
            "-",
        ]
    )
    measured = _measure(analyzed.stderr)
    norm = (
        f"{target}:measured_I={measured['input_i']}:measured_TP={measured['input_tp']}"
        f":measured_LRA={measured['input_lra']}:measured_thresh={measured['input_thresh']}"
        f":offset={measured['target_offset']}:linear=true:print_format=json"
    )
    encoding = video_encoding(profile, params)
    out.parent.mkdir(parents=True, exist_ok=True)
    _execute(
        [
            *common,
            "-i",
            str(video),
            "-filter_complex",
            graph + "," + norm + ",aresample=48000" + pad + "[out]",
            "-map",
            "2:v:0",
            "-map",
            "[out]",
            *encoding,
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-movflags",
            "+faststart",
            "-map_metadata",
            "-1",
            str(out),
        ]
    )
    report = verify_media(out, profile, duration)
    # Measure the encoded AAC stream too: true peaks can change during encoding.
    encoded = _measure(
        _execute(
            [
                ff,
                "-nostdin",
                "-hide_banner",
                "-nostats",
                "-i",
                str(out),
                "-vn",
                "-af",
                target + ":print_format=json",
                "-f",
                "null",
                "-",
            ]
        ).stderr
    )
    if abs(encoded["input_i"] - profile.lufs) > 1.5 or encoded["input_tp"] > -0.3:
        raise ValueError(f"成片响度或真峰值不合格 {encoded}")
    return {
        **report,
        "lufs": encoded["input_i"],
        "true_peak_db": encoded["input_tp"],
        "target_lufs": profile.lufs,
        "variations": params,
    }
