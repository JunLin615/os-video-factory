"""Convert word intervals to readable short lines without moving a boundary."""

import re
from collections import defaultdict

from core.audio.edge import split_sentence
from core.models import AudioTimeline, WordTiming


def _pause_ends(words: list[WordTiming], source: str) -> set[int]:
    """Edge often omits punctuation, while estimated words retain it."""
    punctuation = re.compile(r"[。！？；，、：,.;!?]")
    pauses = set()
    cursor = 0
    for i, w in enumerate(words):
        pos = source.find(w.text, cursor)
        gap = source[cursor:pos] if pos >= cursor else ""
        if pos >= cursor:
            cursor = pos + len(w.text)
        if i and (punctuation.search(gap) or punctuation.match(words[i - 1].text[-1])):
            pauses.add(words[i - 1].end_ms)
    return pauses


def _break_lines(words: list[WordTiming], pauses: set[int], budget: int) -> list[list[WordTiming]]:
    """Minimize ragged lines and lonely suffixes. Prefer punctuation and natural pauses."""
    n = len(words)
    breaks = {n}
    for i in range(1, n):
        end = words[i - 1].end_ms
        if end in pauses or words[i].start_ms - end > 280:
            breaks.add(i)
    costs = [float("inf")] * n + [0.0]
    stops = [0] * n
    for i in reversed(range(n)):
        size = 0
        for j in range(i + 1, n + 1):
            size += len(words[j - 1].text)
            if size > budget and j > i + 1:
                break
            score = costs[j] + 2 + ((budget - size) / budget) ** 2 * 5
            if j not in breaks:
                score += 6
                if (
                    words[j - 1].text[-1] in "的和了把到第与在是从或点"
                    or words[j].text[0] in "米角片瞳距率"
                ):
                    score += 5
            if size <= 2 and n > 2:
                score += 10
            if score < costs[i]:
                costs[i], stops[i] = score, j
    lines = []
    i = 0
    while i < n:
        lines.append(words[i : stops[i]])
        i = stops[i]
    return lines


def caption_pages(timeline: AudioTimeline, portrait: bool) -> list[dict]:
    by_shot = defaultdict(list)
    for word in timeline.words:
        by_shot[word.segment_id].append(word)
    pages = []
    for segment in timeline.segments:
        words = by_shot[segment.segment_id]
        if not words:
            words = [w for s in segment.sentences or [segment] for w in split_sentence(s)]
        pauses = _pause_ends(words, segment.text)
        lines = _break_lines(words, pauses, 12 if portrait else 17)
        i = 0
        while i < len(lines):
            count = 1 if i == 0 and len(lines) % 2 else 2
            rows = lines[i : i + count]
            first, last = rows[0][0], rows[-1][-1]
            pages.append(
                {
                    "start": segment.start_ms if i == 0 else first.start_ms,
                    "end": (
                        lines[i + count][0].start_ms
                        if i + count < len(lines)
                        else min(segment.end_ms, last.end_ms + 360)
                    ),
                    "rows": [[[w.text, w.start_ms, w.end_ms] for w in row] for row in rows],
                    "pause_after": [
                        w.end_ms for row in rows for w in row[:-1] if w.end_ms in pauses
                    ],
                }
            )
            i += count
    return pages
