"""Qwen voice enrollment and paragraph synthesis via DashScope's HTTP API."""

import asyncio
import base64
import json
import logging
import mimetypes
import os
import re
import struct
import time
import unicodedata
from collections import deque
from difflib import SequenceMatcher
from functools import partial
from pathlib import Path

import httpx

from core.audio.base import TTSProvider
from core.audio.edge import split_sentence
from core.audio.pcm import RATE, Boundaries, align_words, assemble, decode_audio, valley_cuts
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


def _estimate(shot: Shot, pcm: bytes, start_ms: int, end_ms: int) -> tuple[list[WordTiming], SegmentTiming]:
    # Only the clip boundaries are measured. Keep the original text for captions.
    segment = SegmentTiming(
        segment_id=shot.segment_id, text=shot.narration, start_ms=start_ms, end_ms=end_ms
    )
    return align_words(pcm, split_sentence(segment)), segment


def _clean(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())


def _monotone(records, duration):
    # Reserve one millisecond per remaining token, including at the PCM tail.
    result = []
    previous = 0
    for i, (key, begin, end) in enumerate(records):
        limit = duration - (len(records) - i - 1)
        begin = max(previous, min(begin, limit - 1))
        end = max(begin + 1, min(end, limit))
        result.append((key, begin, end))
        previous = end
    return result


def _sse(response: httpx.Response) -> tuple[bytes, list[tuple[str, int, int]]]:
    audio = bytearray()
    records = []
    seen_sentences = set()
    for line in response.iter_lines():
        line = line.strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if not data or data == "[DONE]":
            continue
        try:
            output = json.loads(data)["output"]
            chunk = (output.get("audio") or {}).get("data")
            if chunk:
                audio.extend(base64.b64decode(chunk, validate=True))
            if output.get("type") == "sentence-end":
                sentence = output["sentence"]
                event = json.dumps(sentence, sort_keys=True)
                if event in seen_sentences:
                    continue
                seen_sentences.add(event)
                for word in sentence["words"]:
                    key = _clean(word["text"])
                    if key:
                        records.append((key, int(word["begin_time"]), int(word["end_time"])))
        except (ValueError, KeyError, TypeError, AttributeError):
            raise ValueError("百炼 SSE 事件格式错误或合成失败") from None

    # Streaming WAV length fields can be placeholders. Count the actual samples.
    if audio.startswith(b"RIFF"):
        if (len(audio) < 44 or audio[8:16] != b"WAVEfmt " or audio[36:40] != b"data"
                or struct.unpack_from("<IHHIIHH", audio, 16) != (16, 1, 1, RATE, RATE*2, 2, 16)):
            raise ValueError("百炼 SSE WAV 格式不是 24kHz 单声道 16-bit PCM")
        del audio[:44]
    if not audio or len(audio) % 2:
        raise ValueError("百炼 SSE PCM 为空或采样不完整")
    duration = len(audio) * 1000 // (2 * RATE)
    return bytes(audio), _monotone(records, duration)


def _spread(text, begin, end):
    for i, char in enumerate(text):
        yield (char, begin + (end - begin) * i // len(text),
               begin + (end - begin) * (i + 1) // len(text))


def _repair(expected, stream, words, duration):
    matcher = SequenceMatcher(None, expected, stream, autojunk=False)
    if not stream or matcher.ratio() < 0.85:
        raise ValueError("百炼逐字内容与分镜不符")
    chars = [item for word in words for item in _spread(*word)]
    repaired = []
    for tag, a, b, i, j in matcher.get_opcodes():
        if tag == "equal":
            repaired.extend(chars[i:j])
        elif a < b:
            left = chars[i - 1][2] if i else 0
            right = chars[j][1] if j < len(chars) else duration
            repaired.extend(_spread(expected[a:b], left, right))
    return _monotone(repaired, duration)


def _measured(shot: Shot, tokens: list[WordTiming], cut_ms: int, start: int, end: int):
    # The sample clock includes pauses and all previous requests.
    offset = start - cut_ms
    words = [w.model_copy(update={"start_ms": w.start_ms + offset, "end_ms": w.end_ms + offset})
             for w in tokens]
    return words, SegmentTiming(segment_id=shot.segment_id, text=shot.narration,
                                start_ms=words[0].start_ms, end_ms=words[-1].end_ms)


class DashScopeVCProvider(TTSProvider):
    def _native(self, shots: list[Shot], words: list[tuple[str, int, int]], *, duration_ms=None):
        # Intersect display-unit and provider-token boundaries in spoken text.
        # A pronunciation expansion gets one span covering all its native words.
        terms = sorted(self.lexicon, key=len, reverse=True)
        pattern = re.compile("|".join([*map(re.escape, terms), r"(?s:.)"]))
        stream = "".join(key for key, _, _ in words)
        expected = "".join(_clean(self.preprocess(s.narration)) for s in shots)
        if not stream:
            raise ValueError("百炼缺少分镜逐字时间戳")
        if duration_ms is None:
            duration_ms = words[-1][2]
        if expected != stream:
            words = _repair(expected, stream, words, duration_ms)
            stream = expected
        if words and words[-1][2] > duration_ms:
            raise ValueError("百炼逐字时间戳超出音频时长")
        cursor = index = 0
        result = []
        for shot in shots:
            consumed = cursor
            units = {}
            for match in pattern.finditer(shot.narration):
                original = match[0]
                spoken = _clean(self.preprocess(original))
                if not stream.startswith(spoken, cursor):
                    raise ValueError(f"百炼逐字内容与分镜不符 {shot.segment_id}")
                # Keep every unchanged character, including the 铷 in 铷87.
                prefix = 0
                for i, char in enumerate(original, 1):
                    key = _clean(char)
                    if not spoken.startswith(key, prefix):
                        break
                    prefix += len(key)
                    units[cursor + prefix] = match.start() + i
                cursor += len(spoken)
                units[cursor] = match.end()
            tokens = []
            pos = 0
            while consumed < cursor:
                begin = words[index][1]
                while True:
                    key, _, end = words[index]
                    index += 1
                    consumed += len(key)
                    if consumed > cursor:
                        raise ValueError("百炼单词跨越分镜，缺少精确切点")
                    if consumed in units:
                        break
                stop = units[consumed]
                tokens.append(WordTiming(segment_id=shot.segment_id, text=shot.narration[pos:stop],
                                         start_ms=begin, end_ms=end))
                pos = stop
            if not tokens:
                raise ValueError(f"百炼缺少分镜逐字时间戳 {shot.segment_id}")
            result.append(tokens)
        if index != len(words):
            raise ValueError("百炼逐字时间戳存在多余内容")
        return result

    async def synthesize(self, script: VideoScript, out: Path) -> AudioTimeline:
        base, headers = _connection()
        headers["X-DashScope-SSE"] = "enable"
        voice = _voice_id(self.voice.voice)
        async with httpx.AsyncClient(timeout=120) as client:

            blocks: list[list[Shot]] = []
            block_length = 0
            for i, shot in enumerate(script.segments):
                text = self.preprocess(shot.narration)
                if (not blocks or script.segments[i-1].pause_after_ms >= 600
                        or block_length + len(text) > 450):
                    blocks.append([])
                    block_length = 0
                blocks[-1].append(shot)
                block_length += len(text)

            remaining = iter(blocks)
            pending: deque[tuple[bytes, Boundaries]] = deque()
            anchor_rate: float | None = None

            def _spoken_len(text: str) -> int:
                return sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff" or ch.isalnum())

            async def _fetch_block(shots: list[Shot], block: list[str], rate_override: float | None):
                payload = {
                    "model": self.voice.model,
                    "parameters": {"word_timestamp_enabled": True},
                    "input": {
                        "text": "".join(block),
                        "voice": voice,
                        "language_type": self.voice.language,
                    },
                }
                if rate_override is not None:
                    payload["parameters"]["rate"] = round(max(0.5, min(2.0, rate_override)), 2)
                elif self.voice.rate_pct:
                    rate = round(max(0.5, min(2.0, 1.0 + self.voice.rate_pct / 100.0)), 2)
                    payload["parameters"]["rate"] = rate
                try:
                    response = await client.post(base + SPEECH_PATH, headers=headers, json=payload)
                    if not response.is_success:
                        raise RuntimeError(f"百炼请求失败 HTTP {response.status_code}")
                    if ("text/event-stream" in response.headers.get("content-type", "").lower()
                            or re.search(rb"(?m)^\s*data:", response.content)):
                        pcm, words = _sse(response)
                        try:
                            groups = self._native(shots, words, duration_ms=len(pcm) * 1000 // (2 * RATE))
                        except ValueError as exc:
                            logging.getLogger(__name__).warning(
                                "百炼 SSE 逐字对齐失败（%s），复用 PCM 回退到谷底切分和字幕估时：%s",
                                shots[0].segment_id, exc,
                            )
                            return pcm, None
                        return pcm, groups
                    audio = await _audio_bytes(client, _output(response))
                    pcm = await asyncio.to_thread(decode_audio, audio)
                    return pcm, None
                except (httpx.HTTPError, httpx.InvalidURL) as exc:
                    raise RuntimeError(
                        f"百炼语音请求失败 {shots[0].segment_id} {type(exc).__name__}"
                    ) from None

            def _rate_stats(shots: list[Shot], pcm: bytes, groups: list[list[WordTiming]] | None) -> tuple[float, float]:
                dur_s = max(len(pcm) / (2 * RATE), 0.1)
                total_chars = sum(_spoken_len(s.narration) for s in shots)
                block_rate = total_chars / dur_s
                max_seg = block_rate
                if groups:
                    for s, g in zip(shots, groups):
                        sc = _spoken_len(s.narration)
                        if sc >= 35 and g:
                            sd = max((g[-1].end_ms - g[0].start_ms) / 1000.0, 0.1)
                            max_seg = max(max_seg, sc / sd)
                return block_rate, max_seg

            async def segment_audio(shot: Shot):
                nonlocal anchor_rate
                if pending:
                    return pending.popleft()
                shots = next(remaining)
                block = [self.preprocess(s.narration) for s in shots]
                block_chars = sum(_spoken_len(s.narration) for s in shots)
                base_rate = 1.0 + self.voice.rate_pct / 100.0
                target = anchor_rate if anchor_rate is not None else 4.85
                best = None
                rate_override = None
                max_attempts = 3 if block_chars >= 40 else 1
                for attempt in range(max_attempts):
                    pcm, groups = await _fetch_block(shots, block, rate_override)
                    b_rate, m_rate = _rate_stats(shots, pcm, groups)
                    score = abs(b_rate - target) + max(0.0, m_rate - 5.45) * 1.5
                    if best is None or score < best[0]:
                        best = (score, b_rate, pcm, groups)
                    steady = (
                        3.8 <= b_rate <= 5.45
                        and m_rate <= 5.55
                        and (anchor_rate is None or 0.86 <= b_rate / anchor_rate <= 1.14)
                    )
                    if block_chars < 40 or groups is None or steady or attempt == max_attempts - 1:
                        break
                    eff = max(b_rate, m_rate * 0.96) if b_rate > target or m_rate > 5.55 else b_rate
                    scale = target / max(eff, 1.0)
                    cur = rate_override if rate_override is not None else base_rate
                    rate_override = max(0.82, min(1.12, cur * scale))
                    logging.getLogger(__name__).info(
                        "百炼分块语速偏离（%s: %.2f / 峰值 %.2f 字/秒，目标 %.2f），调整 rate=%.2f 重试第 %d 次",
                        shots[0].segment_id, b_rate, m_rate, target, rate_override, attempt + 1,
                    )

                _, chosen_rate, pcm, groups = best
                if block_chars >= 40 and anchor_rate is None:
                    anchor_rate = max(4.5, min(5.2, chosen_rate))
                if groups is not None:
                    cuts_ms = [0, *(group[0].start_ms for group in groups[1:])]
                    cuts = [ms * RATE // 1000 for ms in cuts_ms] + [len(pcm) // 2]
                    for i, group in enumerate(groups):
                        clip = pcm[2 * cuts[i]:2 * cuts[i + 1]]
                        pending.append((clip, partial(_measured, shots[i], group, cuts_ms[i])))
                    return pending.popleft()
                cuts = await asyncio.to_thread(valley_cuts, pcm, block)
                for item, a, b in zip(shots, cuts, cuts[1:]):
                    clip = pcm[2*a:2*b]
                    pending.append((clip, partial(_estimate, item, clip)))
                return pending.popleft()

            return await assemble(script, out, segment_audio, pause_floor_ms=600)
