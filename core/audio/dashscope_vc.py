"""Qwen voice enrollment and per-shot synthesis via DashScope's HTTP API."""

import asyncio
import base64
import mimetypes
import os
import re
import time
from functools import partial
from pathlib import Path

import httpx

from core.audio.base import TTSProvider
from core.audio.edge import split_sentence
from core.audio.pcm import assemble, decode_audio
from core.config import DEFAULT_VC_MODEL
from core.models import AudioTimeline, SegmentTiming, Shot, VideoScript, WordTiming
from core.storage import load_environment, project_root

BASE_URL = "https://dashscope.aliyuncs.com"
ENROLL_PATH = "/api/v1/services/audio/tts/customization"
SPEECH_PATH = "/api/v1/services/audio/tts/SpeechSynthesizer"


def _connection(api_key: str | None = None) -> tuple[str, dict[str, str]]:
    load_environment(project_root())
    key = (api_key or os.getenv("DASHSCOPE_API_KEY", "")).strip()
    if not key:
        raise ValueError("未设置 DASHSCOPE_API_KEY")
    base = os.getenv("DASHSCOPE_BASE_URL", "").strip() or BASE_URL
    return base.rstrip("/"), {"Authorization": f"Bearer {key}"}


def _output(response: httpx.Response) -> dict:
    # Error bodies may echo private audio, text or voice identifiers.
    if not response.is_success:
        raise RuntimeError(f"百炼请求失败 HTTP {response.status_code}")
    try:
        data = response.json()
    except ValueError:
        raise ValueError("百炼响应不是有效的 JSON") from None
    if isinstance(data, dict) and isinstance(data.get("output"), dict):
        return data["output"]
    raise ValueError("百炼响应缺少 output")


def enroll_voice(
    audio_path: Path,
    preferred_name: str,
    *,
    target_model: str = DEFAULT_VC_MODEL,
    api_key: str | None = None,
) -> dict:
    """Return a script-friendly mapping. Never persist the account's voice ID."""
    if not preferred_name.strip() or not target_model.strip():
        raise ValueError("音色前缀和目标模型不能为空")
    mime = {".wav": "audio/wav", ".mp3": "audio/mpeg", ".m4a": "audio/mp4"}.get(
        audio_path.suffix.lower()
    ) or mimetypes.guess_type(audio_path.name)[0]
    if not mime or not mime.startswith("audio/"):
        raise ValueError("无法识别音频类型，请提供 WAV、MP3 或 M4A 等音频文件")
    audio = audio_path.read_bytes()
    if not audio:
        raise ValueError("干声音频为空")
    base, headers = _connection(api_key)
    payload = {
        "model": "voice-enrollment",
        "input": {
            "action": "create_voice",
            "target_model": target_model,
            "prefix": preferred_name,
            "audio": f"data:{mime};base64,{base64.b64encode(audio).decode('ascii')}",
        },
    }
    try:
        response = httpx.post(base + ENROLL_PATH, headers=headers, json=payload, timeout=120)
    except (httpx.HTTPError, httpx.InvalidURL) as exc:
        raise RuntimeError(f"百炼音色注册失败 {type(exc).__name__}") from None
    out = _output(response)
    voice = out.get("voice_id") or out.get("voice")
    if not isinstance(voice, str) or not voice.strip():
        raise ValueError("百炼响应缺少 output.voice_id")
    voice = voice.strip()
    for _ in range(30):
        try:
            poll = httpx.post(
                base + ENROLL_PATH,
                headers=headers,
                json={
                    "model": "voice-enrollment",
                    "input": {"action": "query_voice", "voice_id": voice},
                },
                timeout=30,
            )
        except (httpx.HTTPError, httpx.InvalidURL) as exc:
            raise RuntimeError(f"百炼音色状态查询失败 {type(exc).__name__}") from None
        status = _output(poll).get("status")
        if status == "OK":
            break
        if status in ("UNDEPLOYED", "FAILED"):
            raise RuntimeError(f"百炼音色审核未通过 {status}")
        time.sleep(2)
    else:
        raise RuntimeError("百炼音色就绪轮询超时")
    return {
        "voice_id": voice,
        "preferred_name": preferred_name,
        "target_model": target_model,
    }


def _voice_id(voice: str) -> str:
    if not voice.startswith("env:"):
        return voice
    name = voice[4:]
    if not re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_]*", name):
        raise ValueError("音色环境变量名无效")
    value = os.getenv(name, "").strip()
    if not value:
        raise ValueError(f"未设置音色环境变量 {name}")
    return value


async def _audio_bytes(client: httpx.AsyncClient, output: dict) -> bytes:
    audio = output.get("audio")
    if not audio or not isinstance(audio, dict):
        raise ValueError("百炼响应缺少 output.audio")
    url, data = audio.get("url"), audio.get("data")
    if isinstance(url, str) and url.strip():
        # The download is a signed URL on a different host. Never forward the API key.
        response = await client.get(url, follow_redirects=True)
        if not response.is_success or not response.content:
            raise RuntimeError(f"百炼音频下载失败 HTTP {response.status_code}")
        return response.content
    if isinstance(data, str) and data.strip():
        if data.startswith("data:"):
            data = data.partition(",")[2]
        try:
            decoded = base64.b64decode(data.strip(), validate=True)
        except ValueError:
            raise ValueError("百炼 output.audio.data 不是有效的 Base64") from None
        if decoded:
            return decoded
    raise ValueError("百炼响应缺少 output.audio.url 或 output.audio.data")


def _estimate(shot: Shot, start_ms: int, end_ms: int) -> tuple[list[WordTiming], SegmentTiming]:
    # Only the clip boundaries are measured. Keep the original text for captions.
    segment = SegmentTiming(
        segment_id=shot.segment_id, text=shot.narration, start_ms=start_ms, end_ms=end_ms
    )
    return split_sentence(segment), segment


class DashScopeVCProvider(TTSProvider):
    async def synthesize(self, script: VideoScript, out: Path) -> AudioTimeline:
        base, headers = _connection()
        voice = _voice_id(self.voice.voice)
        async with httpx.AsyncClient(timeout=120) as client:

            async def segment_audio(shot: Shot):
                payload = {
                    "model": self.voice.model,
                    "input": {
                        "text": self.preprocess(shot.narration),
                        "voice": voice,
                        "language_type": self.voice.language,
                    },
                }
                if self.voice.rate_pct:
                    rate = round(max(0.5, min(2.0, 1.0 + self.voice.rate_pct / 100.0)), 2)
                    payload["parameters"] = {"rate": rate}
                try:
                    response = await client.post(base + SPEECH_PATH, headers=headers, json=payload)
                    audio = await _audio_bytes(client, _output(response))
                except (httpx.HTTPError, httpx.InvalidURL) as exc:
                    raise RuntimeError(
                        f"百炼语音请求失败 {shot.segment_id} {type(exc).__name__}"
                    ) from None
                pcm = await asyncio.to_thread(decode_audio, audio)
                return pcm, partial(_estimate, shot)

            return await assemble(script, out, segment_audio)
