"""Deterministic matrix-wide checks usable offline and before admission to the archive."""

import math
import re
import unicodedata
from collections import Counter
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from functools import lru_cache
from pathlib import Path

from core.config import GateRules, Settings
from core.models import VideoScript
from core.quality_gate.topics import load_topics, topic_key
from core.storage import ledger_lock, read_model, write_json


@dataclass(frozen=True)
class Match:
    script_id: str
    jaccard: float
    cosine: float


@dataclass(frozen=True)
class GateResult:
    issues: list[str]
    closest: Match | None

    @property
    def passed(self) -> bool:
        return not self.issues

    def to_dict(self) -> dict:
        return {"passed": self.passed, **asdict(self)}


def language_issues(text: str, rules: GateRules, banned: list[str]) -> list[str]:
    compact = re.sub(r"\s+", "", unicodedata.normalize("NFKC", text))
    raw = topic_key(compact)
    issues = [f"禁用词 {p}" for p in [*rules.phrases, *banned] if topic_key(p) in raw]
    for regex in rules.regex:
        if re.search(regex, compact, re.IGNORECASE) or re.search(regex, raw, re.IGNORECASE):
            issues.append(f"模板句 {regex}")
    rule = rules.structure
    # Keep sentence endings so that a single "为啥呢？" or repeated punctuation is harmless.
    parts = re.split(r"([。！？!?；;\n]+|(?<!\d)\.(?!\d))", text)
    sentences = []
    consecutive = 0
    for i in range(0, len(parts), 2):
        sentence = topic_key(parts[i])
        if not sentence:
            continue
        sentences.append(sentence)
        ending = parts[i + 1] if i + 1 < len(parts) else ""
        if len(sentence) <= rule.short_question_chars and re.search(r"[？?]", ending):
            consecutive += 1
            if consecutive == rule.consecutive_questions:
                issues.append(f"连续机械短问句 {consecutive} 句")
        else:
            consecutive = 0
    if len(sentences) >= rule.min_sentences:
        starts = Counter(s[: rule.prefix_chars] for s in sentences)
        # Match repeated causal, conditional and contrast structures even when nouns change.
        patterns = [
            r"^如果.+就",
            r"^只要.+就",
            r"^因为.+所以",
            r"^不是.+而是",
            r"^从.+到",
            r"^越.+越",
            r"^当.+时",
            r"^.{1,6}是.+的关键$",
        ]
        repeated = max(starts.values())
        for pattern in patterns:
            repeated = max(repeated, sum(bool(re.search(pattern, s)) for s in sentences))
        if repeated / len(sentences) >= rule.repeated_ratio:
            issues.append(f"句式单一 {repeated}/{len(sentences)}")
    if not raw:
        issues.append("缺少有效口播")
    return issues


def fingerprint(text: str, n: int, vocabulary: dict) -> tuple[set[str], Counter]:
    return _fingerprint(text, n, tuple(vocabulary))


@lru_cache(maxsize=4096)
def _fingerprint(text: str, n: int, vocabulary: tuple[str, ...]) -> tuple[set[str], Counter]:
    # A 30-day validation pass compares each script many times. Reuse tokenization.
    plain = topic_key(text)
    grams = {plain[i : i + n] for i in range(max(1, len(plain) - n + 1))}
    # Longest known optics terms first, Latin words/numbers intact, fallback to single Hanzi.
    terms = "|".join(re.escape(s.casefold()) for s in sorted(vocabulary, key=len, reverse=True))
    words = re.findall(
        rf"(?:{terms})|[a-z]+|\d+(?:\.\d+)?|[^\W_]", unicodedata.normalize("NFKC", text).casefold()
    )
    return grams, Counter(w for w in words if w)


def compare(a, b) -> tuple[float, float]:
    ga, wa = a
    gb, wb = b
    jac = len(ga & gb) / max(1, len(ga | gb))
    dot = sum(n * wb[w] for w, n in wa.items())
    norm = math.sqrt(sum(n * n for n in wa.values()) * sum(n * n for n in wb.values()))
    return jac, min(1.0, dot / norm) if norm else 0.0


def check_script(
    script: VideoScript,
    history: list[VideoScript],
    settings: Settings,
    *,
    now: datetime | None = None,
) -> GateResult:
    now = now or datetime.now(UTC)
    persona = settings.personas.get(script.persona_id)
    if not persona:
        raise ValueError(f"未知人设 {script.persona_id}")
    rules = settings.rules
    cfg = rules.dedup
    issues = language_issues(script.narration, rules, persona.banned)
    current = fingerprint(script.narration, cfg.ngram, settings.pronunciation)
    closest = None
    worst = -1
    for past in history:
        if not now - timedelta(days=cfg.days) <= past.created_at <= now:
            continue
        j, c = compare(current, fingerprint(past.narration, cfg.ngram, settings.pronunciation))
        severity = max(j / cfg.jaccard, c / cfg.cosine)
        if severity > worst:
            worst, closest = severity, Match(past.script_id, j, c)
    if closest and worst >= 1:
        issues.append(f"与历史脚本 {closest.script_id} 重复")
    return GateResult(issues, closest)


def read_archive(root: Path) -> list[VideoScript]:
    records = [
        read_model(p, VideoScript) for p in sorted((root / "data/archive_scripts").rglob("*.json"))
    ]
    if any("created_at" not in r.model_fields_set for r in records):
        raise ValueError("脚本台账缺失入库时间 created_at")
    if len({r.script_id.casefold() for r in records}) != len(records):
        raise ValueError("脚本台账 ID 重复")
    return records


def inspect_script(
    root: Path, settings: Settings, script: VideoScript, *, archive: bool = False, no_archive: bool = False
) -> GateResult:
    if script.persona_id not in settings.personas:
        raise ValueError(f"未知人设 {script.persona_id}")
    directory = root / "data/archive_scripts"
    if archive and no_archive:
        raise ValueError("入库与跳过档案不能同时启用")
    with nullcontext() if no_archive else ledger_lock(directory):
        history = [] if no_archive else read_archive(root)
        topic = load_topics(root, settings).get(script.topic_id)
        if (topic and topic.claimed_by_persona not in (None, script.persona_id)) or (
            topic and topic.category != settings.personas[script.persona_id].category
        ):
            raise ValueError("选题与人设认领不一致")
        if archive and (not topic or topic.claimed_by_persona != script.persona_id):
            raise ValueError("入库前需要已认领的选题")
        for past in history:
            if past.script_id.casefold() == script.script_id.casefold():
                if past.model_dump(exclude={"created_at"}) != script.model_dump(
                    exclude={"created_at"}
                ):
                    raise ValueError(f"脚本 ID 已存在 {past.script_id}")
                history.remove(past)
                archive = False
                break
        result = check_script(script, history, settings)
        if result.passed and archive:
            archived_at = datetime.now(UTC)
            record = script.model_copy(update={"created_at": archived_at})
            write_json(directory / f"{script.script_id}.json", record.model_dump(mode="json"))
        return result


def validate_archive(root: Path, settings: Settings, topics: dict) -> int:
    now = datetime.now(UTC)
    records = sorted(read_archive(root), key=lambda s: s.created_at)
    recent = []
    for record in records:
        if record.created_at > now:
            raise ValueError(f"未来脚本 {record.script_id}")
        topic = topics.get(record.topic_id)
        if not topic or topic.claimed_by_persona != record.persona_id:
            raise ValueError(f"脚本与选题认领人不一致 {record.script_id}")
        if record.created_at >= now - timedelta(days=settings.rules.dedup.days):
            result = check_script(record, recent, settings, now=now)
            if not result.passed:
                raise ValueError(f"{record.script_id} {result.issues}")
            recent.append(record)
    return len(records)


# Narration reuses the language checks and fingerprints defined above.
from core.quality_gate.narration import (  # noqa: E402
    NarrationMetrics as NarrationMetrics,
    NarrationReport as NarrationReport,
    check_narration_batch as check_narration_batch,
    check_narration_naturalness as check_narration_naturalness,
)
