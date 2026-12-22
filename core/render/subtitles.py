"""Convert word intervals to readable short lines without moving a boundary."""

import re
from collections import defaultdict

from core.audio.edge import split_sentence
from core.models import AudioTimeline, WordTiming

# Some providers time individual Hanzi. Protect boundaries without changing their tokens.
_TERMS = """
光学 入瞳 出瞳 口径 孔径 数值孔径 镜头 镜片 镜组 镜架 镜筒 滤镜 直径 半径 焦距
入瞳口径 入瞳直径 光学系统 光学设计 光学镜头 投影镜头 光学元件 光学玻璃 定焦 变焦
视场 视角 焦点 焦平面 像面 像素 成像 画面 光圈 光阑 光轴 光源 光路 光束 光线
波长 激光 合束 分束 入射 反射 折射 折射率 透镜 反射镜 曲率 曲面 球面 非球面
干涉 衍射 色差 球差 像散 像差 镀膜 光栅 准直 边缘 中心 分辨率 通光量 大光圈
明场 斜照 晶圆 检测 微镜 数字微镜 投影 投影机 吸光筒 翻转 开态 关态 方向
毫米 厘米 微米 纳米 单位 参数 设计 系统 结构 位置 距离 比例 对比 测量 计算
可以 需要 看到 看看 这个 那个 一个 一组 同一 因为 所以 为什么 多少 这些
其实 如果 但是 时候 只能 还是 已经 这里 这样 就是 没有 不同 通过 改变
""".split()
_TERM = re.compile("|".join(sorted(_TERMS, key=len, reverse=True)))


def _inside_terms(words: list[WordTiming], pauses: set[int]) -> set[int]:
    offsets, parts, size = {}, [], 0
    for i, word in enumerate(words):
        offsets[size] = i
        # An omitted comma must not glue two unrelated characters into one term.
        part = word.text + (" " if word.end_ms in pauses else "")
        parts.append(part)
        size += len(part)
    return {
        offsets[pos]
        for match in _TERM.finditer("".join(parts))
        for pos in range(match.start() + 1, match.end())
        if pos in offsets
    }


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
    protected = _inside_terms(words, pauses)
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
            if j in protected or (j < n and words[j].text[0] in "，。！？、；：”）》,.!?"):
                score += 1000  # last resort for overlong, indivisible native tokens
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


def _page_sizes(lines: list[list[WordTiming]], pauses: set[int]) -> list[int]:
    """Use the fewest pages, placing any single row where the speaker takes a breath."""
    sizes = [2] * (len(lines) // 2)
    if len(lines) % 2:
        def cost(i: int) -> int:
            left, right = lines[i - 1][-1], lines[i][0]
            if left.end_ms in pauses or right.start_ms - left.end_ms > 280:
                return 0
            return 2 if left.text[-1] in "的和了把到第与在是从或" else 1

        # Moving the single row past a pair changes just one page boundary.
        score = best = position = 0
        for i in range(1, len(lines), 2):
            score += cost(i + 1) - cost(i)
            if score < best:
                best, position = score, (i + 1) // 2
        sizes.insert(position, 1)
    return sizes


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
        for count in _page_sizes(lines, pauses):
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
