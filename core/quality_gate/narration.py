"""Offline checks for plain-text narration drafts, before storyboarding."""

import re
from dataclasses import asdict, dataclass
from itertools import combinations
from pathlib import Path

from core.config import GateRules, Settings
from core.quality_gate import compare, fingerprint, language_issues

_SENTENCE_END = re.compile(r"[。！？!?\r\n]+")
_CLAUSE = re.compile(r"[^，,、；;：:]+")
_ENUM = re.compile(
    r"第[一二三四五六][，,、：:\s]?[个种关项条块颗步点层]?|其[一二三四]|[一二三四]是"
)
_PARTICLE = re.compile(r"[吗呢吧啊嘛呀]")
_SPOKEN = re.compile(r"[的了把来里吗呢吧啊嘛呀就]")
_INTERJECTION = {"好", "哎", "嗯", "对", "你看", "那你看", "你看吧", "行"}


@dataclass(frozen=True)
class NarrationMetrics:
    chars: int
    sentences: int
    clauses: int
    semicolons: int
    max_clauses: int
    max_sentence_chars: int
    avg_clauses: float
    list_markers: int
    le_count: int
    le_per_100: float
    particles: int
    max_short_run: int
    bare_short_clauses: int
    bare_short_ratio: float

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class NarrationReport:
    metrics: NarrationMetrics
    issues: list[str]
    step1_checked: bool = False
    step1_passed: bool = False
    step2_changed: bool = False

    @property
    def passed(self) -> bool:
        return not self.issues

    def to_dict(self) -> dict:
        return {"passed": self.passed, **asdict(self)}


def _compact(text: str) -> str:
    return "".join(text.split())


def _measure(text: str, min_chars: int) -> tuple[NarrationMetrics, list[str]]:
    chars = len(_compact(text))
    issues = []
    semicolons = list(re.finditer(r"[；;]", text))
    if semicolons:
        pos = semicolons[0].start()
        excerpt = text[max(0, pos - 18) : pos + 19]
        issues.append(f"书面分号 {len(semicolons)} 处，改用句号「。」拆成独立句「{excerpt}」")

    sentences = clauses = max_length = max_clauses = max_run = 0
    busiest = ""
    bare = []
    for raw in _SENTENCE_END.split(text):
        sentence = raw.strip()
        if not sentence:
            continue
        # Keep offsets in the original sentence for excerpts, even around Latin units.
        count = run = longest = 0
        run_excerpt = ""
        for match in _CLAUSE.finditer(sentence):
            clause = _compact(match.group())
            if not clause:
                continue
            count += 1
            if len(clause) <= 8 and clause not in _INTERJECTION and not _SPOKEN.search(clause):
                bare.append(match.group().strip())
            if len(clause) <= 7 and clause not in _INTERJECTION and not _SPOKEN.search(clause):
                if not run:
                    start = match.start()
                run += 1
                if run > longest:
                    longest = run
                    run_excerpt = sentence[start : min(match.end(), start + 40)]
            else:
                run = 0
        if not count:
            continue
        length = len(_compact(sentence))
        sentences += 1
        clauses += count
        max_run = max(max_run, longest)
        max_length = max(max_length, length)
        if count > max_clauses:
            max_clauses, busiest = count, sentence
        if count > 6 or length > 95:
            issues.append(
                f"单句 {count} 个分句、{length} 字（上限 6 个分句、95 字），请拆句「{sentence[:40]}」"
            )
        if longest >= 3:
            issues.append(f"连续 {longest} 个光杆短分句，请展开「{run_excerpt}」")

    markers = list(_ENUM.finditer(text))
    le_count = text.count("了")
    metrics = NarrationMetrics(
        chars=chars,
        sentences=sentences,
        clauses=clauses,
        semicolons=len(semicolons),
        max_clauses=max_clauses,
        max_sentence_chars=max_length,
        avg_clauses=clauses / max(1, sentences),
        list_markers=len(markers),
        le_count=le_count,
        le_per_100=100 * le_count / max(1, chars),
        particles=len(_PARTICLE.findall(text)),
        max_short_run=max_run,
        bare_short_clauses=len(bare),
        bare_short_ratio=len(bare) / max(1, clauses),
    )
    if chars < min_chars:
        return metrics, []

    if metrics.avg_clauses > 3.8:
        issues.append(
            f"平均每句 {metrics.avg_clauses:.3f} 个分句（{clauses}/{sentences}，上限 3.8），"
            f"请拆开密集句「{busiest[:40]}」"
        )
    if len(markers) >= 2:
        examples = "、".join(f"「{text[m.start() : m.start() + 12]}」" for m in markers[:3])
        issues.append(f"清单枚举标记 {len(markers)} 处，请改成自然口语过渡{examples}")
    if metrics.le_per_100 < 0.80:
        excerpt = max(text.split("了"), key=len).strip()[:40]
        issues.append(
            f"「了」每百字 {metrics.le_per_100:.3f} 次（{le_count}/{chars} 字，至少 0.80 次），"
            f"请补回口语虚词「{excerpt}」"
        )
    required = 2 if chars >= 350 else 1
    if metrics.particles < required:
        excerpt = max(_PARTICLE.split(text), key=len).strip()[:40]
        issues.append(
            f"语气词 {metrics.particles} 个（{chars} 字，至少 {required} 个），"
            f"请补回自然微信语音语气词（吗/呢/吧/啊/嘛/呀）「{excerpt}」"
        )
    if metrics.bare_short_ratio > 0.28:
        examples = "、".join(f"「{c}」" for c in bare[:3])
        issues.append(
            f"裸短分句占比 {metrics.bare_short_ratio:.2%}（{len(bare)}/{clauses}，上限 28%），"
            f"请展开{examples}"
        )
    return metrics, issues


def check_narration_naturalness(
    text: str,
    rules: GateRules,
    banned: list[str] = (),
    *,
    step1_text: str | None = None,
    min_chars: int = 180,
) -> NarrationReport:
    issues = language_issues(text, rules, list(banned))
    metrics, style_issues = _measure(text, min_chars)
    report = NarrationReport(metrics, issues + style_issues)
    if step1_text is None or metrics.chars < min_chars:
        return report

    report.step1_checked = True
    report.step2_changed = text != step1_text
    initial = check_narration_naturalness(step1_text, rules, banned, min_chars=min_chars)
    if initial.metrics.chars < 120:
        report.issues.append(
            f"Step 1 初稿仅 {initial.metrics.chars} 字，至少 120 字「{step1_text.strip()[:40]}」"
        )
    else:
        report.step1_passed = initial.passed
        if not initial.passed and not report.step2_changed:
            report.issues.append(
                f"Step 1 有 {len(initial.issues)} 项未通过，Step 2 原样复制，"
                f"请松绑改写「{text.strip()[:40]}」"
            )
    return report


def _read_step1(path: Path, directory: Path) -> str:
    candidates = [directory / path.name]
    if path.name.endswith("_step2.txt"):
        candidates.insert(0, directory / (path.name.removesuffix("_step2.txt") + "_step1.txt"))
    for candidate in candidates:
        if candidate.is_file() and not candidate.samefile(path):
            return candidate.read_text(encoding="utf-8-sig")
    raise FileNotFoundError("缺少 Step 1 初稿，查找过 " + "、".join(map(str, candidates)))


def check_narration_batch(
    paths: list[Path],
    settings: Settings,
    *,
    persona_id: str | None = None,
    step1_dir: Path | None = None,
) -> dict:
    """Count individual passes separately from pairwise conflicts, both gate the batch."""
    if persona_id is not None and persona_id not in settings.personas:
        raise ValueError(f"未知人设 {persona_id}")
    banned = settings.personas[persona_id].banned if persona_id is not None else []
    results = []
    fingerprints = []
    for path in paths:
        try:
            text = path.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeError) as exc:
            results.append({"path": str(path), "passed": False, "issues": [str(exc)]})
            continue
        step1 = None
        errors = []
        if step1_dir is not None:
            try:
                step1 = _read_step1(path, step1_dir)
            except (OSError, UnicodeError) as exc:
                errors.append(str(exc))
        report = check_narration_naturalness(text, settings.rules, banned, step1_text=step1)
        report.issues.extend(errors)
        results.append({"path": str(path), **report.to_dict()})
        if len(paths) >= 2:
            fingerprints.append((str(path), fingerprint(text, 4, settings.pronunciation)))

    pair_issues = []
    limit = settings.rules.dedup.jaccard
    for (left, a), (right, b) in combinations(fingerprints, 2):
        score, _ = compare(a, b)
        if score > limit:
            pair_issues.append({"left": left, "right": right, "jaccard": score, "limit": limit})
    passed = sum(row["passed"] for row in results)
    return {
        "ok": bool(results) and passed == len(results) and not pair_issues,
        "count": len(results),
        "passed": passed,
        "failed": len(results) - passed,
        "results": results,
        "pair_issues": pair_issues,
    }
